"""Tag songs with NVIDIA Music Flamingo.

Usage:
    from flamingo_tag import load_model, tag_song
    model = load_model()
    tags = tag_song(model, "music/song.mp3", 10)

Requires: torch (CUDA), transformers>=5.15, accelerate, bitsandbytes, soundfile, torchaudio,
av (PyAV, for formats libsndfile can't read such as WebM/Opus/M4A).
Model license: NVIDIA OneWay Noncommercial License (non-commercial research use only).
"""

from __future__ import annotations

import re
import types
from dataclasses import dataclass
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF
from transformers import (
    AttentionInterface,
    AutoProcessor,
    BitsAndBytesConfig,
    DynamicCache,
    MusicFlamingoForConditionalGeneration,
)
from transformers.integrations.sdpa_attention import repeat_kv, sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

MODEL_ID = "nvidia/music-flamingo-2601-hf"
SAMPLE_RATE = 16_000  # Music Flamingo expects 16 kHz mono audio
AUDIO_WINDOW_BATCH = 2  # 30 s audio windows encoded per audio-tower call
PREFILL_CHUNK = 1024  # prompt tokens per language-model prefill step

_PROMPT = (
    "List the {n} most relevant descriptive tags for this song. Tags should cover "
    "genre, subgenre, mood, instrumentation, vocal style, tempo feel, era and production "
    "style. Each tag must be a single word or a short phrase of at most three words "
    "(e.g. 'female vocals' is one tag). "
    "Do not include the artist name or song title. Order the tags from most to least "
    "relevant and output them as a single comma-separated list with nothing else."
)


def _sdpa_no_gqa(module, query, key, value, attention_mask, **kwargs):
    """SDPA with K/V heads expanded up front.

    Stock transformers passes `enable_gqa=True` to SDPA when there is no padding mask,
    which only the flash kernel supports. Windows PyTorch builds ship without flash
    attention, so SDPA silently falls back to the math kernel and materialises the
    full (heads x seq x seq) attention matrix: ~13 GB for a 4-minute song. Expanding
    K/V first lets the memory-efficient kernel run instead.
    """
    groups = getattr(module, "num_key_value_groups", 1)
    key, value = repeat_kv(key, groups), repeat_kv(value, groups)
    proxy = types.SimpleNamespace(num_key_value_groups=1, is_causal=getattr(module, "is_causal", True))
    return sdpa_attention_forward(proxy, query, key, value, attention_mask, **kwargs)


AttentionInterface.register("sdpa_no_gqa", _sdpa_no_gqa)
AttentionMaskInterface.register("sdpa_no_gqa", sdpa_mask)


@dataclass
class FlamingoTagger:
    """Bundle of the loaded model and its processor."""

    model: Any
    processor: Any


def load_model(model_id: str = MODEL_ID) -> FlamingoTagger:
    """Load Music Flamingo onto a single ~10 GB GPU.

    The Qwen2.5-7B language model is quantized to 8-bit (bitsandbytes LLM.int8);
    the audio encoder and projector stay in fp16. The token-embedding table and the
    LM head (~1 GB each) live in CPU RAM: generation only needs one embedding lookup
    and one LM-head row-vector product per step, which is cheap on CPU, and moving
    them off the GPU keeps peak VRAM around 8.2 GB for a 7-minute song.
    """
    processor = AutoProcessor.from_pretrained(model_id)
    quant = BitsAndBytesConfig(
        load_in_8bit=True,
        llm_int8_skip_modules=["audio_tower", "multi_modal_projector", "lm_head"],
        llm_int8_enable_fp32_cpu_offload=True,  # allows the CPU entries in device_map
    )
    device_map = {
        "model.audio_tower": 0,
        "model.multi_modal_projector": 0,
        "model.pos_emb": 0,
        "model.language_model.embed_tokens": "cpu",
        "model.language_model.layers": 0,
        "model.language_model.norm": 0,
        "model.language_model.rotary_emb": 0,
        "lm_head": "cpu",
    }
    model = MusicFlamingoForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config=quant,
        dtype=torch.float16,  # LLM.int8 matmuls run in fp16
        device_map=device_map,
    )
    model.config.text_config._attn_implementation = "sdpa_no_gqa"
    model.eval()
    _run_on_cpu(model.model.language_model.embed_tokens, torch.float16)
    _run_on_cpu(model.lm_head, torch.float32)  # CPU fp16 matmuls are slow
    _batch_audio_tower(model.model.audio_tower, AUDIO_WINDOW_BATCH)
    return FlamingoTagger(model=model, processor=processor)


def _run_on_cpu(module: torch.nn.Module, dtype: torch.dtype) -> None:
    """Execute a CPU-mapped module on the CPU itself.

    accelerate's default for "cpu" entries in a device map is to keep the weights in RAM
    but stream them to the GPU on *every* forward call (1-2 GB per generated token for
    the LM head). Instead, materialise the weights on CPU and only move the small
    activations across.
    """
    from accelerate.hooks import remove_hook_from_module

    weights = module._hf_hook.weights_map["weight"]
    remove_hook_from_module(module)
    module.weight = torch.nn.Parameter(weights.to("cpu", dtype), requires_grad=False)

    def to_cpu(mod, args):
        x = args[0].to("cpu")
        return (x.to(dtype) if x.is_floating_point() else x,) + args[1:]

    module.register_forward_pre_hook(to_cpu)
    module.register_forward_hook(lambda mod, args, out: out.to(0, torch.float16 if dtype == torch.float16 else out.dtype))


def _batch_audio_tower(tower: torch.nn.Module, batch: int) -> None:
    """Make the audio encoder process 30 s windows `batch` at a time.

    Windows are encoded independently, so this gives identical results while capping
    the encoder's activation memory regardless of song length.
    """
    forward = tower.forward

    def batched_forward(input_features, input_features_mask=None, **kwargs):
        outs = [
            forward(input_features[i : i + batch], input_features_mask=input_features_mask[i : i + batch], **kwargs)
            for i in range(0, input_features.shape[0], batch)
        ]
        outs[0].last_hidden_state = torch.cat([o.last_hidden_state for o in outs])
        return outs[0]

    tower.forward = batched_forward


def _decode_with_av(path: str) -> tuple[np.ndarray, int]:
    """Decode any FFmpeg-supported file to mono float32 using PyAV."""
    import av

    with av.open(path) as container:
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=stream.rate)
        chunks = [
            r.to_ndarray().reshape(-1)
            for frame in container.decode(stream)
            for r in resampler.resample(frame)
        ]
        chunks += [r.to_ndarray().reshape(-1) for r in resampler.resample(None)]
        return np.concatenate(chunks), stream.rate


def _load_audio(path: str) -> np.ndarray:
    """Decode an audio file to a 16 kHz mono float32 array."""
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
    except sf.LibsndfileError:  # e.g. WebM/Opus saved with a .mp3 extension
        mono, sr = _decode_with_av(path)
    wav = torch.from_numpy(np.ascontiguousarray(mono))
    if sr != SAMPLE_RATE:
        wav = AF.resample(wav, sr, SAMPLE_RATE)
    return wav.numpy()


_DASHES = str.maketrans({c: "-" for c in "‐‑‒–—−"})


def _parse_tags(text: str, n: int) -> list[str]:
    """Split model output into clean, de-duplicated tags (first n kept)."""
    tags: list[str] = []
    seen: set[str] = set()
    for raw in re.split(r"[,\n;]", text.translate(_DASHES)):
        tag = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", raw)  # list markers
        tag = re.sub(r"\s+", " ", tag).strip().strip("\"'`.#").strip()
        if not tag or len(tag.split()) > 4 or tag.lower() in seen:
            continue
        seen.add(tag.lower())
        tags.append(tag)
        if len(tags) >= n:
            break
    return tags


@torch.inference_mode()
def tag_song(model: FlamingoTagger, song: str, n: int) -> list[str]:
    """Return at most `n` descriptive tags for the audio file at `song`."""
    if n <= 0:
        return []
    m, processor = model.model, model.processor

    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": _PROMPT.format(n=n)},
                {"type": "audio", "path": song},
            ],
        }
    ]
    prompt = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], audio=[_load_audio(song)], return_tensors="pt")
    input_ids = inputs["input_ids"]

    # Prefill all but the last prompt token in chunks; a song is ~750 tokens per 30 s,
    # and prefilling them in one pass would not fit in 10 GB of VRAM.
    cache = _prefill(m, input_ids, inputs["input_features"], inputs["input_features_mask"])

    out = m.generate(
        input_ids=input_ids.to(0),
        attention_mask=torch.ones_like(input_ids, device=0),
        past_key_values=cache,
        max_new_tokens=16 * n + 32,
        do_sample=False,
    )
    text = processor.batch_decode(out[:, input_ids.shape[1]:], skip_special_tokens=True)[0]
    return _parse_tags(text, n)


def _prefill(m, input_ids, input_features, input_features_mask) -> DynamicCache:
    """Merge audio into the prompt embeddings and fill a KV cache chunk by chunk."""
    core = m.model
    input_ids = input_ids.to(0)
    embeds = core.get_input_embeddings()(input_ids)  # lookup runs on CPU, result on GPU
    audio = core.get_audio_features(
        input_features.to(0, torch.float16), input_features_mask.to(0), input_ids=input_ids, return_dict=True
    ).pooler_output
    mask = core.get_placeholder_mask(input_ids, inputs_embeds=embeds, audio_features=audio)
    embeds = embeds.masked_scatter(mask, audio.to(embeds.dtype))
    del audio

    cache = DynamicCache(config=m.config.get_text_config(decoder=True))
    for start in range(0, input_ids.shape[1] - 1, PREFILL_CHUNK):
        end = min(start + PREFILL_CHUNK, input_ids.shape[1] - 1)
        core.language_model(inputs_embeds=embeds[:, start:end], past_key_values=cache, use_cache=True)
    return cache
