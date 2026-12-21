"""CPU parity checks for the S3Gen self-attention checkpoint layout."""
import importlib.util
import math
from pathlib import Path
import unittest

import torch
import torch.nn.functional as F


SOURCE = Path(__file__).resolve().parents[1] / "src/chatterbox/models/s3gen/matcha/s3_attention.py"
spec = importlib.util.spec_from_file_location("_s3_attention", SOURCE)
s3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s3)
CONFIG = dict(dim=256, num_attention_heads=8, attention_head_dim=64, dropout=0.0, activation_fn="gelu")


def reference(x, bias, state):
    """Independent expression for Diffusers' pre-norm attention and exact GELU."""
    def linear(tensor, key):
        return F.linear(tensor, state[key + ".weight"], state.get(key + ".bias"))

    def norm(tensor, key):
        return F.layer_norm(tensor, (256,), state[key + ".weight"], state[key + ".bias"])

    h = norm(x, "norm1")
    q, k, v = (linear(h, "attn1.to_" + name).unflatten(-1, (8, 64)) for name in "qkv")
    scores = torch.einsum("bqhd,bkhd->bhqk", q, k) / math.sqrt(64)
    if bias is not None:
        scores = scores + bias.unsqueeze(1)
    heads = torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1), v)
    residual = x + linear(heads.flatten(2), "attn1.to_out.0")
    projected = linear(norm(residual, "norm3"), "ff.net.0.proj")
    gelu = projected * 0.5 * (1 + torch.erf(projected / math.sqrt(2)))
    return residual + linear(gelu, "ff.net.2")


class S3AttentionTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(47)
            self.block = s3.BasicTransformerBlock(**CONFIG).cpu().eval()
            self.x = torch.randn(2, 7, 256)
        padding = torch.zeros(2, 1, 7)
        padding[0, :, -2:] = -1e10
        padding[1, :, -1:] = -1e10
        causal = torch.full((7, 7), -1e10).triu(diagonal=1)
        self.biases = (None, padding, torch.minimum(padding, causal))

    @torch.inference_mode()
    def test_explicit_attention_and_gelu(self):
        state = self.block.state_dict()
        for name in "qkv":
            self.assertEqual(state[f"attn1.to_{name}.weight"].shape, (512, 256))
            self.assertNotIn(f"attn1.to_{name}.bias", state)
        self.assertEqual(state["attn1.to_out.0.weight"].shape, (256, 512))
        self.assertEqual(state["attn1.to_out.0.bias"].shape, (256,))
        self.assertEqual(state["ff.net.0.proj.weight"].shape, (1024, 256))
        for bias in self.biases:
            with self.subTest(shape=None if bias is None else bias.shape):
                actual = self.block(self.x, attention_mask=bias, timestep=torch.zeros(2))
                expected = reference(self.x, bias, state)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)

    @unittest.skipUnless(importlib.util.find_spec("diffusers"), "Optional Diffusers reference unavailable")
    @torch.inference_mode()
    def test_diffusers_checkpoint_and_outputs(self):
        from diffusers.models.attention import BasicTransformerBlock
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(84)
            official = BasicTransformerBlock(**CONFIG).cpu().eval()
        self.block.load_state_dict(official.state_dict(), strict=True)
        for bias in self.biases:
            with self.subTest(shape=None if bias is None else bias.shape):
                expected = official(self.x, attention_mask=bias)
                actual = self.block(self.x, attention_mask=bias)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
