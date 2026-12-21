"""Run with ComfyUI on PYTHONPATH. No model weights or downloads required."""
import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
if not (torch.cuda.is_available() or (hasattr(torch.backends, "mps") and torch.backends.mps.is_available())):
    from comfy.cli_args import args
    args.cpu = True
from comfy import model_management as mm
from comfy.model_patcher import ModelPatcher


ROOT = Path(__file__).resolve().parents[1]


def package(name, path):
    module = ModuleType(name)
    module.__path__ = [str(path)]
    return module


class ChatterboxTest(unittest.TestCase):
    def test_attention_hooks_are_scoped(self):
        path = ROOT / "src/chatterbox/models/t3/inference"
        with patch.dict(sys.modules, {"_spy": package("_spy", path)}):
            analyzer = importlib.import_module("_spy.alignment_stream_analyzer")
        layer = torch.nn.Linear(2, 2)
        other = layer.register_forward_hook(lambda *args: None)
        tfmr = SimpleNamespace(layers=[SimpleNamespace(self_attn=layer)] * 16,
                               config=SimpleNamespace(output_attentions=False))
        for _ in range(3):
            spy = analyzer.AlignmentStreamAnalyzer(tfmr, None, (0, 2))
            self.assertTrue(tfmr.config.output_attentions)
            spy.close()
            self.assertFalse(tfmr.config.output_attentions)
            self.assertEqual(list(layer._forward_hooks), [other.id])
        other.remove()

    def test_reuse_and_cancel(self):
        model = SimpleNamespace(
            t3=torch.nn.Linear(2, 2), ve=torch.nn.Linear(2, 2),
            s3gen=torch.nn.Linear(2, 2), conds=None, sr=24000,
        )
        load = Mock(return_value=model)
        handler = SimpleNamespace(
            DEFAULT_MTL_MODEL_PACK_NAME="tiny",
            load_chatterbox_multilingual_tts_model=load,
        )
        device = mm.get_torch_device()
        other = ModelPatcher(torch.nn.Linear(2, 2), device, torch.device("cpu"))
        mm.load_model_gpu(other)
        self.addCleanup(mm.unload_model_and_clones, other)
        with patch.dict(sys.modules, {
            "_cb_test": package("_cb_test", ROOT),
            "_cb_test.chatterbox_handler": handler,
            "torchaudio": None,
        }):
            node = importlib.import_module("_cb_test.node").ChatterboxTTSNode()
            before = mm.loaded_models()

            def generate(*args, **kwargs):
                self.assertIsNone(model.conds)
                devices = {m.weight.device.type for m in (model.t3, model.s3gen, model.ve)}
                self.assertEqual(devices, {mm.get_torch_device().type})
                model.conds = object()
                return torch.ones(12, device=model.device)

            model.generate = generate
            for _ in range(2):
                out, = node.generate("test", "en", 0.5, 0.5, 1.0, 0)
                self.assertEqual(out["waveform"].device.type, "cpu")
                self.assertEqual(out["waveform"].shape, (1, 1, 12))
                self.assertIsNone(model.conds)
            model.generate = Mock(side_effect=KeyboardInterrupt)
            with self.assertRaises(KeyboardInterrupt):
                node.generate("test", "en", 0.5, 0.5, 1.0, 0)
            load.assert_called_once_with("tiny", "cpu")
            self.assertTrue(all(m.weight.device.type == "cpu" for m in (model.t3, model.s3gen, model.ve)))
            self.assertEqual(mm.loaded_models(), before)

    def test_voice_restore_and_wav_cleanup(self):
        # Use a real PCM round trip without the optional synthesis libraries.
        class Conditions:
            def __init__(self):
                self.t3 = SimpleNamespace(emotion_adv=0.5)
                self.gen = {"prompt": torch.tensor([1.0])}

            def to(self, device):
                self.gen["prompt"] = self.gen["prompt"].to(device)
                return self

        defaults = Conditions()
        model = SimpleNamespace(
            t3=torch.nn.Linear(2, 2), ve=torch.nn.Linear(2, 2),
            s3gen=torch.nn.Linear(2, 2), conds=defaults, sr=24000,
        )
        handler = SimpleNamespace(
            DEFAULT_MTL_MODEL_PACK_NAME="tiny",
            load_chatterbox_multilingual_tts_model=Mock(return_value=model),
        )
        with patch.dict(sys.modules, {
            "_cb_voice": package("_cb_voice", ROOT),
            "_cb_voice.chatterbox_handler": handler,
            "torchaudio": None,
        }):
            node_module = importlib.import_module("_cb_voice.node")
            pcm = importlib.import_module("_cb_voice._wave_io")
            node = node_module.ChatterboxTTSNode()
            ref = {"waveform": torch.full((1, 1, 32), 0.25), "sample_rate": 16000}
            paths = []
            close = Mock()

            def generate(text, audio_prompt_path, **kwargs):
                self.assertIsNot(model.conds, defaults)
                self.assertIsNot(model.conds.t3, defaults.t3)
                self.assertIsNot(model.conds.gen, defaults.gen)
                self.assertEqual(model.conds.t3.emotion_adv, 0.5)
                self.assertEqual(model.conds.gen["prompt"].item(), 1.0)
                model.conds.t3.emotion_adv = 0.9
                model.conds.gen["prompt"] = None
                if audio_prompt_path:
                    paths.append(Path(audio_prompt_path))
                    waveform, sr = pcm.load(audio_prompt_path)
                    torch.testing.assert_close(waveform, ref["waveform"][0])
                    self.assertEqual(sr, ref["sample_rate"])
                    model.conds = object()
                if text == "cancel":
                    model.t3.patched_model = SimpleNamespace(
                        alignment_stream_analyzer=SimpleNamespace(close=close))
                    model.t3.compiled = True
                    raise KeyboardInterrupt
                return torch.ones((1, 20), device=model.device, requires_grad=True)

            model.generate = generate
            with self.assertRaises(KeyboardInterrupt):
                node.generate("cancel", "zh", 0.9, 0.5, 1, 0, ref)
            close.assert_called_once()
            self.assertIsNone(model.t3.patched_model)
            self.assertFalse(model.t3.compiled)
            for value in [ref, None, ref, None]:
                out, = node.generate("test", "en", 0.5, 0.5, 1, 0, value)
                self.assertIs(model.conds, defaults)
                self.assertFalse(out["waveform"].requires_grad)
                self.assertEqual(out["waveform"].device.type, "cpu")
                self.assertEqual(out["waveform"].shape, (1, 1, 20))
            self.assertEqual(len(paths), 3)
            self.assertTrue(all(not path.exists() for path in paths))
            handler.load_chatterbox_multilingual_tts_model.assert_called_once()

            def fail_save(path, *args):
                paths.append(Path(path))
                raise OSError("simulated failed WAV write")

            with patch.object(node_module, "save_reference_wave", fail_save):
                with self.assertRaisesRegex(OSError, "failed WAV"):
                    node.generate("error", "zh", 0.5, 0.5, 1, 0, ref)
            self.assertEqual(len(paths), 4)
            self.assertFalse(paths[-1].exists())

    def test_failed_backend_constructor_closes_hooks(self):
        path = ROOT / "src/chatterbox/models"
        with patch.dict(sys.modules, {"_cb_models": package("_cb_models", path)}):
            t3 = importlib.import_module("_cb_models.t3.t3")
            layer = torch.nn.Linear(2, 2)
            cfg = SimpleNamespace(output_attentions=False)
            tfmr = SimpleNamespace(layers=[SimpleNamespace(self_attn=layer)] * 16, config=cfg)
            stub = SimpleNamespace(
                hp=t3.T3Config.multilingual(), tfmr=tfmr, cfg=cfg,
                device=torch.device("cpu"), speech_emb=layer, speech_head=layer,
                prepare_input_embeds=Mock(return_value=(None, 1)),
            )
            with patch.object(t3, "T3HuggingfaceBackend", side_effect=RuntimeError("constructor")):
                with self.assertRaisesRegex(RuntimeError, "constructor"):
                    t3.T3.inference(stub, t3_cond=None, text_tokens=torch.tensor([[255, 0]]))
            self.assertFalse(layer._forward_hooks)
            self.assertFalse(cfg.output_attentions)

    def test_position_buffer_offloads_without_new_checkpoint_keys(self):
        path = ROOT / "src/chatterbox/models/s3gen/transformer"
        with patch.dict(sys.modules, {"_cb_emb": package("_cb_emb", path)}):
            embedding = importlib.import_module("_cb_emb.embedding")
        encoder = embedding.EspnetRelPositionalEncoding(4, 0.0, max_len=3)
        device = mm.get_torch_device()
        encoder.to(device)
        encoder(torch.ones((1, 6, 4), device=device))
        self.assertIn("pe", dict(encoder.named_buffers()))
        self.assertNotIn("pe", encoder.state_dict())
        self.assertEqual(encoder.pe.device.type, device.type)
        encoder.cpu()
        self.assertEqual(encoder.pe.device.type, "cpu")


if __name__ == "__main__":
    unittest.main()
