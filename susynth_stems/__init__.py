"""Splits a song into its drums, bass, vocals and the rest.

An optional add-on to SuSynth (susynth-glicol stems SONG runs it), which
also works by itself. The separating is Demucs's; what is here is the
plain command around it. It downloads one thing, Demucs's model, and only
when told to with --fetch.
"""

import argparse
import os
import re
import sys
from pathlib import Path

VERSION = "0.1.0"
MODEL = "htdemucs"
STEMS = ("drums", "bass", "vocals", "other")

# what the program ends with, for SuSynth to tell what went wrong
OK, FAILED, NO_MODEL = 0, 1, 3


def stem_name(song: Path) -> str:
    """The song's name as a set can write it: My Song (live).mp3 is my_song_live."""
    return re.sub(r"[^a-z0-9]+", "_", song.stem.lower()).strip("_") or "song"


def outputs(song: Path, folder: Path, only: str | None) -> dict[str, Path]:
    """Where each stem goes: my_song_drums.wav and the others."""
    names = [only, "no_" + only] if only else list(STEMS)
    return {n: folder / f"{stem_name(song)}_{n}.wav" for n in names}


def model_here(fetch: bool):
    """Demucs's model from this computer, or, with fetch, from its authors'
    page on Hugging Face. None when it is not here and may not be fetched."""
    if not fetch:
        os.environ["HF_HUB_OFFLINE"] = "1"  # read before huggingface_hub is
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from demucs.hf import get_hf_model  # not get_model: it would fetch from elsewhere unasked
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        model = get_hf_model(MODEL)
    except LocalEntryNotFoundError:
        if fetch:
            raise
        return None
    model.eval()
    return model


def separate(model, song: Path, only: str | None = None, said=lambda done: None):
    """The song's stems by name, each (channels, frames), and their rate."""
    import torch
    from demucs.apply import apply_model
    from demucs.audio import AudioFile

    mix = AudioFile(song).read(streams=0, samplerate=model.samplerate, channels=model.audio_channels)
    if mix.shape[-1] == 0:
        raise ValueError("there is no sound in it")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mean, std = mix.mean(), mix.mean(0).std() + 1e-8
    length = mix.shape[-1]

    def heard(at):
        if at.get("state") == "end":
            said(min(1.0, at.get("segment_offset", 0) / length))

    with torch.no_grad():
        got = apply_model(model, ((mix - mean) / std)[None], device=device, shifts=0, split=True, callback=heard)[0]
    got = got.cpu() * std + mean
    stems = dict(zip(model.sources, got, strict=True))
    if only:
        stems = {only: stems[only], "no_" + only: mix - stems[only]}
    return stems, model.samplerate


def write(stems, rate: int, to: dict[str, Path]) -> None:
    """Writes the stems as 24-bit WAV files, all turned down alike if one
    is too loud for it, so that together they are still the song. No file is
    written over, and when one cannot be written none is left."""
    from demucs.audio import encode_wav

    peak = max(float(s.abs().max()) for s in stems.values())
    gain = min(1.0, 0.99 / peak) if peak > 0 else 1.0
    made: list[Path] = []
    try:
        for name, path in to.items():
            part = path.with_name("." + path.name + ".part")
            try:
                encode_wav(stems[name] * gain, part, rate, bits_per_sample=24)
                place(part, path)
                made.append(path)
            finally:
                part.unlink(missing_ok=True)
    except BaseException:
        for path in made:
            path.unlink(missing_ok=True)
        raise


def place(part: Path, path: Path) -> None:
    """Gives part the name path; FileExistsError when that is taken."""
    try:
        os.link(part, path)
    except FileExistsError:
        raise
    except OSError:  # a disk without hard links (a USB stick, say)
        with open(path, "xb"):  # the name is ours, or this fails
            pass
        os.replace(part, path)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="susynth-stems", description="Splits a song into drums, bass, vocals and other, as WAV files.")
    p.add_argument("song", nargs="?", type=Path, help="a WAV, MP3, FLAC or OGG file")
    p.add_argument("-o", "--out", type=Path, default=Path("."), help="the folder the stems go in (default: here)")
    p.add_argument("--only", choices=STEMS, help="this stem, and everything but it")
    p.add_argument("--fetch", action="store_true", help="download Demucs's model if it is not here (about 90 MB, once)")
    p.add_argument("--version", action="version", version=VERSION)
    a = p.parse_args(argv)
    if a.song is None and not a.fetch:
        p.error("which song?")

    def fail(why, code=FAILED):
        print(f"susynth-stems: {why}", file=sys.stderr)
        return code

    if a.song is not None:
        if not a.song.is_file():
            return fail(f"there is no file {a.song}")
        to = outputs(a.song, a.out, a.only)
        there = [str(f) for f in to.values() if f.exists()]
        if there:
            return fail("already there, and not written over: " + ", ".join(there))
    try:
        model = model_here(a.fetch)
    except Exception as e:  # no network, no room, a page that has gone
        return fail(f"could not get Demucs's model: {e}")
    if model is None:
        return fail("Demucs's model is not on this computer: susynth-stems --fetch downloads it (about 90 MB, once)", NO_MODEL)
    if a.song is None:
        print("Demucs's model is here.")
        return OK

    last = [-1]

    def said(done):
        if int(done * 100) > last[0]:
            last[0] = int(done * 100)
            print(f"\rseparating {last[0]}%", end="", file=sys.stderr, flush=True)

    try:
        stems, rate = separate(model, a.song, a.only, said)
        a.out.mkdir(parents=True, exist_ok=True)
        write(stems, rate, to)
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return fail("stopped: no stems were kept", 130)
    except Exception as e:
        print(file=sys.stderr)
        return fail(f"{a.song.name}: {e}")
    print("\rseparating 100%", file=sys.stderr)
    for f in to.values():
        print(f)
    return OK


if __name__ == "__main__":
    sys.exit(main())
