"""CPU-only T3 regression tests. No external weights, files, downloads or audio."""
from pathlib import Path
import importlib
import os
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import DynamicCache
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

HERE = Path(__file__).resolve().parent
MODELS = Path(os.environ.get("CB_T3_MODELS", HERE.parent / "src/chatterbox/models"))


class T3InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ModuleType("_cb_t3_models")
        path.__path__ = [str(HERE), str(MODELS)]
        sys.modules["_cb_t3_models"] = path
        cls.impl = importlib.import_module("_cb_t3_models.t3.t3")
        cls.backend = importlib.import_module("_cb_t3_models.t3.inference.t3_hf_backend")

    @classmethod
    def tearDownClass(cls):
        for name in list(sys.modules):
            if name == "_cb_t3_models" or name.startswith("_cb_t3_models."):
                sys.modules.pop(name)

    def setUp(self):
        self.stack = torch.random.fork_rng(devices=[])
        self.stack.__enter__()
        self.addCleanup(self.stack.__exit__, None, None, None)
        torch.manual_seed(1)
        self.text = torch.tensor([255, 12, 15, 23, 0])
        self.cond = self.impl.T3Cond(
            speaker_emb=torch.zeros(1, 8), emotion_adv=torch.tensor([0.5]),
        )

    def make_model(self, multilingual=True, gpt=False):
        hp = self.impl.T3Config.multilingual() if multilingual else self.impl.T3Config.english_only()
        hp.use_perceiver_resampler = False
        hp.speaker_embed_size = 8
        hp.max_text_tokens, hp.max_speech_tokens = 32, 12
        hp.start_speech_token, hp.stop_speech_token, hp.speech_tokens_dict_size = 64, 65, 66
        if gpt:
            hp.llama_config_name = "GPT2_medium"
            hp.input_pos_emb = None
            small = dict(hidden_size=64, n_embd=64, n_layer=2, n_head=4, n_positions=128, vocab_size=72, bos_token_id=64, eos_token_id=65)
        else:
            # Keep all multilingual alignment layer/head indices real.
            small = dict(hidden_size=64, intermediate_size=96, head_dim=4, num_hidden_layers=14)
        config = self.impl.LLAMA_CONFIGS[hp.llama_config_name]
        with patch.dict(config, small):
            return self.impl.T3(hp).eval()

    def run_decode(self, model, cfg_weight=0.5):
        text = self.text.repeat(2, 1) if cfg_weight else self.text
        return model.inference(t3_cond=self.cond, text_tokens=text, max_new_tokens=4, cfg_weight=cfg_weight)

    @torch.inference_mode()
    def test_empty_cache_then_incremental_matches_full_context(self):
        model = self.make_model()
        backend = self.impl.T3HuggingfaceBackend(model.cfg, model.tfmr,
            speech_enc=model.speech_emb, speech_head=model.speech_head)
        # Native Llama3 uses scaled high/low frequencies and theta=500000.
        expected, _ = ROPE_INIT_FUNCTIONS["llama3"](model.cfg, torch.device("cpu"))
        torch.testing.assert_close(model.tfmr.rotary_emb.inv_freq, expected)
        self.assertTrue(torch.isfinite(expected).all())
        prefix = torch.randn(1, 5, 64)
        ids = torch.tensor([[64, 3, 15]])
        try:
            empty = DynamicCache(config=model.cfg)
        except TypeError:
            empty = DynamicCache()
        initial = backend.prepare_inputs_for_generation(ids[:, :-1], prefix, cache=empty)
        self.assertEqual(initial["inputs_embeds"].shape, (1, 7, 64))
        output = backend(**initial)
        cache = self.backend.output_cache(output)
        self.assertEqual(cache.get_seq_length(), 7)
        step = backend.prepare_inputs_for_generation(ids, prefix, past_key_values=cache)
        self.assertEqual(step["inputs_embeds"].shape, (1, 1, 64))
        cached = backend(**step)
        self.assertEqual(self.backend.output_cache(cached).get_seq_length(), 8)
        fresh = backend.prepare_inputs_for_generation(ids, prefix, use_cache=False)
        self.assertEqual(fresh["inputs_embeds"].shape, (1, 8, 64))
        full = backend(**fresh)
        torch.testing.assert_close(cached.logits[:, -1], full.logits[:, -1], rtol=1e-4, atol=1e-5)
        self.assertIsNone(self.backend.output_cache(full))

    def test_multilingual_cleanup_on_success_and_repeat(self):
        model = self.make_model()
        initial = list(model.state_dict())
        old = model.tfmr.config.output_attentions
        external = model.tfmr.layers[9].self_attn.register_forward_hook(lambda *_: None)
        self.addCleanup(external.remove)
        for _ in range(2):
            torch.manual_seed(2)
            tokens = self.run_decode(model)
            self.assertEqual(tokens.shape[0], 1)
            self.assertGreater(tokens.numel(), 0)
            self.assertLessEqual(tokens.numel(), 4)
            self.assertIsNone(model.patched_model)
            self.assertFalse(model.compiled)
            self.assertEqual(model.tfmr.config.output_attentions, old)
            self.assertEqual(list(model.tfmr.layers[9].self_attn._forward_hooks), [external.id])
            self.assertEqual(list(model.state_dict()), initial)
            if _ == 0:
                first = tokens
            else:
                torch.testing.assert_close(tokens, first)

    def test_sampling_cancel_constructor_failure_and_retry(self):
        model = self.make_model()
        orig = model.tfmr.config.output_attentions
        with patch.object(torch, "multinomial", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_decode(model)
        self.assertFalse(model.compiled)
        self.assertIsNone(model.patched_model)
        self.assertEqual(model.tfmr.config.output_attentions, orig)
        self.assertFalse(any(l.self_attn._forward_hooks for l in model.tfmr.layers))
        with patch.object(self.impl, "T3HuggingfaceBackend", side_effect=RuntimeError("backend init")):
            with self.assertRaisesRegex(RuntimeError, "backend init"):
                self.run_decode(model)
        self.assertFalse(any(l.self_attn._forward_hooks for l in model.tfmr.layers))
        self.assertGreater(self.run_decode(model).numel(), 0)

    def test_single_english_input_without_cfg_and_learned_positions(self):
        model = self.make_model(multilingual=False)
        sequence = model.speech_pos_emb(self.text[None])
        for i in range(len(self.text)):
            torch.testing.assert_close(model.speech_pos_emb.get_fixed_embedding(i)[0, 0], sequence[i])
        with self.assertRaisesRegex(ValueError, "learned positions"):
            model.speech_pos_emb.get_fixed_embedding(model.speech_pos_emb.emb.num_embeddings)
        with self.assertRaisesRegex(ValueError, "learned positions"):
            model.text_pos_emb(torch.zeros(1, model.text_pos_emb.emb.num_embeddings + 1))
        self.assertGreater(self.run_decode(model, 0.0).numel(), 0)
        self.assertIsNone(model.patched_model)

    def test_turbo_cache(self):
        model = self.make_model(multilingual=False, gpt=True)
        output = model.inference_turbo(self.cond, self.text[None], top_k=8, max_gen_len=3)
        self.assertEqual(output.shape[0], 1)
        self.assertTrue((output < model.hp.speech_tokens_dict_size).all())

    def test_legacy_cache_api(self):
        def old_forward(inputs_embeds, past_key_values=None):
            return SimpleNamespace(past_key_values=past_key_values)
        model = SimpleNamespace(forward=old_forward)
        self.assertEqual(self.backend.cache_input_name(model), "past_key_values")
        keys = torch.zeros(1, 2, 3, 4)
        cache = ((keys, keys.clone()),)
        self.assertIs(self.backend.output_cache(model.forward(None, cache)), cache)
        self.assertTrue(self.backend._has_tokens(cache))
        self.assertFalse(self.backend._has_tokens(()))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
