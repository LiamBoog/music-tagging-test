"""Tag every song in a folder with Music Flamingo and write the results to a CSV.

Usage:
    python tagging_benchmark.py                      # music/ -> tagging_results.csv
    python tagging_benchmark.py --out results.csv --n 10 --music-dir music

The model runs in a separate worker process. A CUDA error (e.g. an intermittent
"illegal memory access") leaves the GPU unusable for the rest of that process, so
when one happens the worker is restarted and the song is retried once.
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import time
from pathlib import Path

AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".opus", ".m4a", ".aac", ".webm"}
MAX_ATTEMPTS = 2  # first try + one retry after a worker restart


def _worker(conn, n: int) -> None:
    """Load the model once, then tag songs sent over `conn` until told to stop."""
    import flamingo_tag as ft

    model = ft.load_model()
    conn.send(("ready", None))
    while (song := conn.recv()) is not None:
        try:
            conn.send(("ok", ft.tag_song(model, song, n)))
        except Exception as e:
            conn.send(("error", f"{type(e).__name__}: {e}"))
            if "CUDA" in str(e):
                return  # CUDA context is poisoned; let the parent start a fresh worker


class Tagger:
    """Owns the worker process and restarts it when it crashes."""

    def __init__(self, n: int):
        self.n = n
        self.proc: mp.Process | None = None
        self.conn = None

    def start(self) -> None:
        start = time.perf_counter()
        print("Loading model...", flush=True)
        self.conn, child = mp.Pipe()
        self.proc = mp.Process(target=_worker, args=(child, self.n), daemon=True)
        self.proc.start()
        status, _ = self._receive()
        if status != "ready":
            raise RuntimeError(f"Model failed to load: {_}")
        print(f"Model loaded in {time.perf_counter() - start:.1f}s", flush=True)

    def stop(self) -> None:
        if self.proc and self.proc.is_alive():
            try:
                self.conn.send(None)
                self.proc.join(timeout=30)
            except (BrokenPipeError, OSError):
                pass
        if self.proc and self.proc.is_alive():
            self.proc.kill()
        self.proc = None

    def _receive(self) -> tuple[str, object]:
        """Wait for the worker's reply, noticing if the process dies instead."""
        while not self.conn.poll(1):
            if not self.proc.is_alive():
                return "error", f"worker process died (exit code {self.proc.exitcode})"
        try:
            return self.conn.recv()
        except EOFError:
            return "error", "worker process died"

    def tag(self, song: str) -> tuple[list[str], str, int]:
        """Return (tags, error, attempts). Retries once on a CUDA error or worker crash."""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            if self.proc is None or not self.proc.is_alive():
                self.start()
            self.conn.send(song)
            status, result = self._receive()
            if status == "ok":
                return result, "", attempt
            error = str(result)
            crashed = "CUDA" in error or not self.proc.is_alive() or "died" in error
            if not crashed:
                return [], error, attempt  # e.g. undecodable file: retrying won't help
            print(f"  worker crashed ({error.splitlines()[0]}); restarting", flush=True)
            self.stop()
        return [], error, attempt


def _duration(song: Path) -> str:
    import flamingo_tag as ft

    try:
        return f"{len(ft._load_audio(str(song))) / ft.SAMPLE_RATE:.1f}"
    except Exception:
        return ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--music-dir", default="music", help="folder of songs (default: music)")
    parser.add_argument("--out", default="tagging_results.csv", help="output CSV (default: tagging_results.csv)")
    parser.add_argument("--n", type=int, default=10, help="tags per song (default: 10)")
    parser.add_argument("--limit", type=int, default=None, help="only tag the first N songs (for quick tests)")
    args = parser.parse_args()

    songs = sorted(p for p in Path(args.music_dir).iterdir() if p.suffix.lower() in AUDIO_EXTENSIONS)
    songs = songs[: args.limit]
    if not songs:
        raise SystemExit(f"No audio files found in {args.music_dir}")

    tagger = Tagger(args.n)
    tagger.start()

    header = ["song", "duration_s", "tagging_time_s", "attempts", "num_tags", "error"]
    header += [f"tag_{i}" for i in range(1, args.n + 1)]
    total = time.perf_counter()
    try:
        # utf-8-sig so Excel shows accented characters correctly
        with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for i, song in enumerate(songs, 1):
                start = time.perf_counter()
                tags, error, attempts = tagger.tag(str(song))
                elapsed = time.perf_counter() - start

                row = [song.name, _duration(song), f"{elapsed:.1f}", attempts, len(tags), error]
                writer.writerow(row + tags + [""] * (args.n - len(tags)))
                f.flush()  # results survive an interrupted run
                status = f"ERROR {error.splitlines()[0]}" if error else ", ".join(tags)
                print(f"[{i}/{len(songs)}] {elapsed:5.1f}s  {song.name}: {status}", flush=True)
    finally:
        tagger.stop()

    print(f"Done: {len(songs)} songs in {time.perf_counter() - total:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
