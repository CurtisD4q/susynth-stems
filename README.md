# susynth-stems

Splits a song into its drums, bass, vocals and everything else, as WAV files. It is an optional
add-on to [susynth-glicol](https://github.com/CurtisD4q/susynth-glicol), and works without it too.

The separating is done by [Demucs](https://github.com/adefossez/demucs) (MIT licence), on this
computer: no song is sent anywhere.

## Install

SuSynth asks about it when it is first installed, and later this adds it:

```
susynth-glicol stems install
```

By itself, with [uv](https://docs.astral.sh/uv/) (or `pipx install` in place of `uv tool install`):

```
uv tool install --torch-backend auto git+https://github.com/CurtisD4q/susynth-stems
susynth-stems --fetch
```

It is large, because Demucs needs PyTorch: about 1 GB, or 5.5 GB with the parts for an NVIDIA
card, which pipx always brings on Linux. `--fetch` downloads Demucs's model, about 90 MB, once;
nothing is downloaded at any other time. Python 3.10 to 3.13.

## Use

```
susynth-stems song.mp3                    song_drums.wav, song_bass.wav, song_vocals.wav, song_other.wav
susynth-stems song.mp3 -o stems           into a folder
susynth-stems song.mp3 --only vocals      song_vocals.wav, and song_no_vocals.wav
```

From SuSynth, `susynth-glicol stems song.mp3` (or `Alt+T` in its editor) puts them in your samples
folder, where a set plays them by name:

```
// fit \song_drums 32 beats
// chop plays slices of \song_drums
```

The stems together are the song. They are 24-bit, at 44.1 kHz, and no file is written over. A
song you split is still its maker's: ask before you release something made from it.

## How well, and how fast

A two-minute song took a minute and a half on two processor cores with no graphics card. Tried on
one SuSynth beat (drums, a sliding 808, pads and piano) whose real parts were known, the drums
and the melody parts came out clean above about 150 Hz. Below that the kick and the 808, which
share the same notes, were partly mixed up. It has not been measured on singing.

## Tests

```
python -m unittest discover -s tests -t .
```

They use an untrained model, so they download nothing, and say nothing of how well songs are
separated.
