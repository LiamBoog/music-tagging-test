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

import contextlib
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
    StoppingCriteria,
    StoppingCriteriaList,
)
from transformers.integrations.sdpa_attention import repeat_kv, sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
from transformers.models.musicflamingo.modeling_musicflamingo import apply_rotary_time_emb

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

    The Qwen2.5-7B language model is quantized to 8-bit (bitsandbytes LLM.int8) and
    stays on the GPU (~6.1 GB). Everything else is kept off it where that is cheap:
    - the token-embedding table and LM head (~1 GB each) run on the CPU: generation
      needs one embedding lookup and one LM-head row-vector product per step;
    - the fp16 audio encoder's 32 layers (~1.2 GB) live in pinned RAM and each layer is
      copied to the GPU only for its own forward call (encoding a 7.5-minute song takes ~1.3 s).
    Measured peak VRAM is ~6.7-7.0 GB for 3-6 minute songs and ~7.1 GB for a 7.5-minute one,
    plus ~0.4 GB of CUDA context.

    This matters on a 10 GB card that also drives the desktop: when the card is
    over-committed, Windows pages GPU memory to system RAM, which is very slow and can end
    in a GPU reset that CUDA reports as "an illegal memory access was encountered".
    """
    processor = AutoProcessor.from_pretrained(model_id)
    quant = BitsAndBytesConfig(
        load_in_8bit=True,
        # Full module-name prefixes: transformers matches these from the start of the name,
        # so a bare "audio_tower" would silently quantize the audio encoder too.
        llm_int8_skip_modules=["model.audio_tower", "model.multi_modal_projector", "lm_head"],
        llm_int8_enable_fp32_cpu_offload=True,  # allows the CPU entries in device_map
    )
    device_map = {
        "model.audio_tower.layers": "cpu",  # streamed to the GPU layer by layer, see below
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
    for layer in model.model.audio_tower.layers:
        _stream_from_pinned_ram(layer, torch.float16)
    return FlamingoTagger(model=model, processor=processor)


def _take_offloaded_weights(module: torch.nn.Module, dtype: torch.dtype, pin: bool = False) -> list:
    """Pull the CPU copies of a "cpu"-mapped module's weights out of accelerate.

    For "cpu" entries in a device map, accelerate leaves the parameters on the meta device
    and keeps the real tensors in a `weights_map` on each submodule's hook. This puts them
    back on the modules as ordinary CPU parameters (pinned if requested), removes the hooks,
    and returns (submodule, name, tensor) for each one.
    """
    from accelerate.hooks import SequentialHook, remove_hook_from_module

    taken = []
    for sub in module.modules():
        hook = getattr(sub, "_hf_hook", None)
        hooks = hook.hooks if isinstance(hook, SequentialHook) else [hook]
        weights_map = next((h.weights_map for h in hooks if getattr(h, "weights_map", None) is not None), None)
        if weights_map is None:
            continue
        for name, param in sub._parameters.items():
            if param is not None:  # e.g. lm_head.bias is None
                t = weights_map[name].to("cpu", dtype)
                taken.append((sub, name, t.pin_memory() if pin else t))
    # Detaching the hooks first: accelerate restores weights to their original device when it
    # detaches, which would otherwise put a second copy of these weights back on the GPU.
    remove_hook_from_module(module, recurse=True)
    for sub, name, t in taken:
        sub._parameters[name] = torch.nn.Parameter(t, requires_grad=False)
    return taken


def _run_on_cpu(module: torch.nn.Module, dtype: torch.dtype) -> None:
    """Execute a CPU-mapped module on the CPU itself.

    accelerate's default for "cpu" entries in a device map is to keep the weights in RAM
    but stream them to the GPU on *every* forward call (1-2 GB per generated token for
    the LM head). Instead, materialise the weights on CPU and only move the small
    activations across.
    """
    _take_offloaded_weights(module, dtype)

    def to_cpu(mod, args):
        x = args[0].to("cpu")
        return (x.to(dtype) if x.is_floating_point() else x,) + args[1:]

    module.register_forward_pre_hook(to_cpu)
    module.register_forward_hook(lambda mod, args, out: out.to(0, torch.float16 if dtype == torch.float16 else out.dtype))


def _stream_from_pinned_ram(module: torch.nn.Module, dtype: torch.dtype) -> None:
    """Keep a "cpu"-mapped module's weights in pinned RAM and copy them to the GPU per forward call.

    Used for the audio encoder layers (~37 MB each): only the layer that is running occupies
    VRAM. Copies from page-locked memory are fast and asynchronous, and the GPU copy is freed
    as soon as the layer returns.
    """
    weights = _take_offloaded_weights(module, dtype, pin=True)

    def load(mod, args):
        for sub, name, pinned in weights:
            sub._parameters[name].data = pinned.to(0, non_blocking=True)

    def unload(mod, args, out):
        for sub, name, pinned in weights:
            sub._parameters[name].data = pinned

    module.register_forward_pre_hook(load)
    module.register_forward_hook(unload)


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


def _is_ffmpeg_only(path: str) -> bool:
    """True for containers libsndfile can't read (WebM/Matroska, MP4/M4A), whatever the extension."""
    with open(path, "rb") as f:
        head = f.read(12)
    return head.startswith(b"\x1a\x45\xdf\xa3") or head[4:8] == b"ftyp"


def _load_audio(path: str) -> np.ndarray:
    """Decode an audio file to a 16 kHz mono float32 array."""
    if _is_ffmpeg_only(path):  # e.g. WebM/Opus saved with a .mp3 extension
        mono, sr = _decode_with_av(path)
    else:
        try:
            data, sr = sf.read(path, dtype="float32", always_2d=True)
            mono = data.mean(axis=1)
        except sf.LibsndfileError:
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


class _StopAfterTags(StoppingCriteria):
    """Stop generating once the output contains `n` complete tags.

    Without this the model sometimes keeps listing tags until max_new_tokens
    (~6 tokens/s on this setup, so a rambling answer can cost 30 s).
    """

    def __init__(self, tokenizer, prompt_len: int, n: int):
        self.tokenizer, self.prompt_len, self.n = tokenizer, prompt_len, n

    def __call__(self, input_ids, scores, **kwargs):
        text = self.tokenizer.decode(input_ids[0, self.prompt_len:], skip_special_tokens=True)
        finished = ",".join(re.split(r"[,\n;]", text)[:-1])  # drop the tag still being written
        done = len(_parse_tags(finished, self.n)) >= self.n
        return torch.full((input_ids.shape[0],), done, dtype=torch.bool, device=input_ids.device)


def tag_song(model: FlamingoTagger, song: str, n: int) -> list[str]:
    """Return at most `n` descriptive tags for the audio file at `song`."""
    if n <= 0:
        return []
    try:
        return _tag_song(model, song, n)
    finally:
        # Hand cached-but-unused VRAM back to the driver so the process only holds what it needs
        # between songs (other apps' usage changes while a long batch runs).
        with contextlib.suppress(Exception):
            torch.cuda.empty_cache()


@torch.inference_mode()
def _tag_song(model: FlamingoTagger, song: str, n: int) -> list[str]:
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
    input_ids = inputs["input_ids"].to(0)

    embeds = m.model.get_input_embeddings()(input_ids)  # lookup runs on CPU, result on GPU
    _merge_audio(m.model, input_ids, embeds, inputs["input_features"], inputs["input_features_mask"])
    cache = _prefill(m.model, embeds)
    del embeds

    out = m.generate(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        past_key_values=cache,
        max_new_tokens=16 * n + 32,
        do_sample=False,
        stopping_criteria=StoppingCriteriaList([_StopAfterTags(processor.tokenizer, input_ids.shape[1], n)]),
    )
    text = processor.batch_decode(out[:, input_ids.shape[1]:], skip_special_tokens=True)[0]
    return _parse_tags(text, n)


def _merge_audio(core, input_ids, embeds, input_features, input_features_mask) -> None:
    """Encode the song a few 30 s windows at a time and write the results into `embeds` in place.

    Same computation as `MusicFlamingoModel.get_audio_features` + `masked_scatter`, but the encoder,
    rotary time embedding (done in float64) and projector only ever hold AUDIO_WINDOW_BATCH windows,
    so memory no longer grows with song length.
    """
    tower = core.audio_tower
    feats = input_features.to(0, torch.float16)
    feats_mask = input_features_mask.to(0)
    _, post_lengths = tower._get_feat_extract_output_lengths(feats_mask.sum(-1).to(torch.long))
    _, window_len = tower._get_feat_extract_output_lengths(torch.tensor(feats.shape[-1]))
    timestamps = core._build_audio_timestamps(input_ids, post_lengths, int(window_len))
    positions = (input_ids[0] == core.config.audio_token_id).nonzero().squeeze(1)

    filled = 0
    for i in range(0, feats.shape[0], AUDIO_WINDOW_BATCH):
        batch = slice(i, i + AUDIO_WINDOW_BATCH)
        hidden = tower(feats[batch], input_features_mask=feats_mask[batch], return_dict=True).last_hidden_state
        cos, sin = core.pos_emb(timestamps[batch].to(hidden.device), seq_len=hidden.shape[-2])
        audio = core.multi_modal_projector(apply_rotary_time_emb(hidden, cos, sin))
        valid = torch.arange(audio.shape[1], device=audio.device)[None, :] < post_lengths[batch, None]
        audio = audio[valid]
        embeds[0, positions[filled : filled + audio.shape[0]]] = audio.to(embeds.dtype)
        filled += audio.shape[0]
    if filled != positions.numel():
        raise RuntimeError(f"audio features ({filled}) don't match audio tokens ({positions.numel()})")


def _prefill(core, embeds) -> DynamicCache:
    """Fill a KV cache with all but the last prompt token, PREFILL_CHUNK tokens at a time.

    A song is ~750 tokens per 30 s; one pass over a long song would not fit in 10 GB.
    """
    cache = DynamicCache(config=core.config.get_text_config(decoder=True))
    length = embeds.shape[1] - 1
    for start in range(0, length, PREFILL_CHUNK):
        end = min(start + PREFILL_CHUNK, length)
        core.language_model(inputs_embeds=embeds[:, start:end], past_key_values=cache, use_cache=True)
    return cache
