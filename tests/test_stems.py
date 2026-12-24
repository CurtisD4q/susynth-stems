"""Run with: python -m unittest. The model's place is taken by one of the
same kind with no training, so nothing is downloaded."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from demucs.apply import BagOfModels
from demucs.audio import AudioFile, encode_wav
from demucs.htdemucs import HTDemucs

import susynth_stems as st


def untrained():
    torch.manual_seed(1)
    m = BagOfModels([HTDemucs(["drums", "bass", "other", "vocals"], channels=16, t_layers=1, segment=4)])
    m.eval()
    return m


class Stems(unittest.TestCase):
    def setUp(self):
        # what unittest's enterContext does, which Python 3.10 lacks
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.enterContext = stack.enter_context
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.song = self.dir / "My Song (live).wav"
        t = torch.arange(48000 * 6) / 48000
        encode_wav(torch.stack([torch.sin(440 * 6.283 * t), torch.sin(330 * 6.283 * t)]) * 0.4, self.song, 48000, bits_per_sample=16)
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def run_it(self, *args):
        with mock.patch.object(st, "model_here", lambda fetch: untrained()):
            return st.main([str(self.song), "-o", str(self.dir / "out"), *args])

    def test_four_stems(self):
        self.assertEqual(self.run_it(), st.OK)
        names = sorted(p.name for p in (self.dir / "out").iterdir())
        self.assertEqual(names, [f"my_song_live_{s}.wav" for s in ("bass", "drums", "other", "vocals")])
        wav = AudioFile(self.dir / "out" / names[0]).read(streams=0)
        self.assertEqual(wav.shape, (2, 44100 * 6))
        # a second time: nothing is written over
        self.assertEqual(self.run_it(), st.FAILED)

    def test_one_and_the_rest_make_the_song(self):
        self.assertEqual(self.run_it("--only", "vocals"), st.OK)
        a, b = (AudioFile(self.dir / "out" / f"my_song_live_{n}.wav").read(streams=0) for n in ("vocals", "no_vocals"))
        mix = AudioFile(self.song).read(streams=0, samplerate=44100, channels=2)
        both = a + b
        gain = float((both * mix).sum() / (mix * mix).sum())
        self.assertLess(float((both - gain * mix).abs().max()), 1e-3)

    def test_no_model_is_said_and_not_fetched(self):
        with mock.patch.dict("os.environ", {"HF_HOME": str(self.dir / "hf")}), mock.patch("huggingface_hub.constants.HF_HUB_CACHE", str(self.dir / "hf")), mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            self.assertEqual(st.main([str(self.song)]), st.NO_MODEL)

    def test_a_disk_without_hard_links(self):
        with mock.patch("os.link", side_effect=OSError(1, "not here")):
            self.assertEqual(self.run_it("--only", "bass"), st.OK)
        self.assertEqual(len(list((self.dir / "out").iterdir())), 2)

    def test_none_is_left_when_one_fails(self):
        real = st.place

        def full(part, path):
            if "vocals" in path.name:
                raise OSError(28, "no space left")
            real(part, path)

        with mock.patch.object(st, "place", full):
            self.assertEqual(self.run_it(), st.FAILED)
        self.assertEqual(list((self.dir / "out").iterdir()), [])

    def test_no_song(self):
        self.assertEqual(st.main([str(self.dir / "none.wav")]), st.FAILED)


if __name__ == "__main__":
    unittest.main()
