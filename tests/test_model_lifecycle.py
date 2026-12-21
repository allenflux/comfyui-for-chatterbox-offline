"""Run with ComfyUI on PYTHONPATH. No model weights or downloads required."""
import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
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
            "torchaudio": ModuleType("torchaudio"),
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


if __name__ == "__main__":
    unittest.main()
