"""Run python tests/test_inference_resources.py without weights or ComfyUI."""
import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch


MODELS = Path(__file__).resolve().parents[1] / "src" / "chatterbox" / "models"


def load_module(name, folder, module):
    # Avoid importing audio backends and the ComfyUI node entry point.
    root = ModuleType(name)
    root.__path__ = [str(folder)]
    sys.modules[name] = root
    try:
        return importlib.import_module(f"{name}.{module}")
    finally:
        # Keep lazily imported PyTorch modules registered.
        for key in list(sys.modules):
            if key == name or key.startswith(name + "."):
                del sys.modules[key]


class InferenceResourcesTest(unittest.TestCase):
    def test_backend_setup_failure_restores_hooks_and_config(self):
        t3 = load_module("_tts_models", MODELS, "t3.t3")
        layer = torch.nn.Linear(2, 2)
        existing = layer.register_forward_hook(lambda *args: None)
        self.addCleanup(existing.remove)
        config = SimpleNamespace(output_attentions=False)
        transformer = SimpleNamespace(
            config=config, layers=[SimpleNamespace(self_attn=layer)] * 16
        )
        model = SimpleNamespace(
            hp=t3.T3Config.multilingual(), tfmr=transformer, cfg=config,
            device=torch.device("cpu"), speech_emb=layer, speech_head=layer,
            prepare_input_embeds=Mock(return_value=(None, 1)),
        )

        for error in (RuntimeError("backend setup"), KeyboardInterrupt()):
            with self.subTest(error=type(error).__name__):
                with patch.object(t3, "T3HuggingfaceBackend", side_effect=error) as backend:
                    with self.assertRaises(type(error)) as raised:
                        t3.T3.inference(
                            model, t3_cond=None, text_tokens=torch.tensor([[255, 0]])
                        )
                backend.assert_called_once()
                self.assertIs(raised.exception, error)
                self.assertEqual(list(layer._forward_hooks), [existing.id])
                self.assertFalse(config.output_attentions)
                self.assertFalse(model.compiled)

    def test_position_cache_follows_module_and_stays_out_of_checkpoints(self):
        embedding = load_module(
            "_tts_embedding", MODELS / "s3gen" / "transformer", "embedding"
        )
        encoder = embedding.EspnetRelPositionalEncoding(4, 0.0, max_len=3)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        encoder.to(device)
        # Force extend_pe() to replace the initial buffer.
        encoder(torch.ones((1, 6, 4), device=device))
        self.assertEqual(encoder.pe.size(1), 11)
        self.assertIs(dict(encoder.named_buffers()).get("pe"), encoder.pe)
        self.assertNotIn("pe", encoder.state_dict())
        before = encoder.pe.cpu().clone()
        # Dtype migration also exercises Module._apply on CPU-only hosts.
        encoder.cpu().double()
        self.assertEqual(encoder.pe.device.type, "cpu")
        torch.testing.assert_close(encoder.pe, before.double())
        encoder.load_state_dict({}, strict=True)


if __name__ == "__main__":
    unittest.main()
