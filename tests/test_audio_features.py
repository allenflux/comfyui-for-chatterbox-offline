"""Offline audio feature checks. No user audio, model files or synthesis."""
import importlib
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def namespace(path):
    name = "_audio_test" + "".join("." + part for part in Path(path).parts)
    module = ModuleType(name)
    module.__path__ = [str(ROOT / path)]
    return name, module


class AudioFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modules = patch.dict(sys.modules, dict(namespace(path) for path in [
            ".", "src", "src/chatterbox", "src/chatterbox/models", "src/chatterbox/models/s3gen",
            "_vendor", "_vendor/perth",
        ]))
        cls.modules.start()
        cls.addClassCleanup(cls.modules.stop)
        base = "_audio_test.src.chatterbox."
        cls.pcm = importlib.import_module("_audio_test._wave_io")
        cls.ops = importlib.import_module(base + "_audio")
        cls.mel = importlib.import_module(base + "models.s3gen.utils.mel")
        cls.xvector = importlib.import_module(base + "models.s3gen.xvector")
        cls.tokenizer = importlib.import_module(base + "models.s3tokenizer.s3tokenizer")
        cls.encoder = importlib.import_module(base + "models.voice_encoder")
        cls.wav = np.sin(np.arange(16000) * (2 * np.pi * 440 / 16000)).astype(np.float32) * 0.5

    def test_reference_audio(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.wav"
            stereo = torch.from_numpy(np.stack([self.wav, self.wav * 0.5]))
            self.pcm.save(path, stereo, 16000)
            ref, rate = self.ops.load_audio(path, sr=24000)
            self.assertEqual((len(ref), rate), (24000, 24000))
            self.assertEqual(np.argmax(abs(np.fft.rfft(ref))), 440)
            restored = self.ops.resample(ref, orig_sr=24000, target_sr=16000)
            # The non-SOXR SciPy fallback has a small, predictable passband ripple.
            self.assertEqual(restored.shape, self.wav.shape)
            np.testing.assert_allclose(restored[100:-100], self.wav[100:-100] * 0.75, atol=0.0008)
        wrapped = np.pad(self.wav, 8192)
        trimmed, bounds = self.ops.trim(wrapped, top_db=20)
        self.assertGreater(bounds[0], 0)
        self.assertLess(bounds[1], len(wrapped))
        self.assertTrue(np.array_equal(trimmed, wrapped[slice(*bounds)]))

    def test_kaiser_fast(self):
        wav = self.ops.resample(self.wav, orig_sr=16000, target_sr=11025, res_type="kaiser_fast")
        self.assertEqual(wav.shape, (11025,))
        self.assertEqual(wav.dtype, np.float32)
        self.assertEqual(np.argmax(abs(np.fft.rfft(wav))), 440)

    def test_s3gen_mel_and_kaldi(self):
        wav = torch.from_numpy(self.wav)
        mel = self.mel.mel_spectrogram(wav[:14400])
        self.assertEqual(mel.shape, (1, 80, 30))
        self.assertTrue(torch.isfinite(mel).all())
        features, lengths, times = self.xvector.extract_feature([wav, wav[:8000]])
        self.assertEqual(features.shape, (2, 98, 80))
        self.assertEqual(lengths, [98, 48])
        self.assertEqual(times, [16000, 8000])
        self.assertTrue(torch.isfinite(features).all())

    @torch.inference_mode()
    def test_voice_encoder(self):
        model = self.encoder.VoiceEncoder().eval()
        vec = model.embeds_from_wavs([self.wav], 16000)
        self.assertEqual(vec.shape, (1, 256))
        self.assertTrue(np.isfinite(vec).all())

    @torch.inference_mode()
    def test_s3_quantization(self):
        # Short synthetic signal, smaller encoder with the original head size.
        m = self.tokenizer
        cfg = m.ModelConfig(n_audio_state=64, n_audio_head=1, n_audio_layer=1)
        init = m.S3TokenizerV2.__init__
        with patch.object(m.S3TokenizerV2, "__init__", lambda self, name: init(self, name, cfg)):
            model = m.S3Tokenizer().eval()
        codes, lengths = model([self.wav, self.wav[:6400]])
        self.assertEqual(codes.shape, (2, 25))
        self.assertEqual(lengths.tolist(), [25, 10])
        self.assertTrue(torch.all((codes >= 0) & (codes < 6561)))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
