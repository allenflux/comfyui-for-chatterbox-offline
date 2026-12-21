from inspect import signature

import torch
from transformers import LlamaConfig, LlamaModel, GenerationMixin
from transformers.models.llama.modeling_llama import LlamaPreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithCrossAttentions


# New Transformers releases use "cache" for both model arguments and outputs.
# Detect the two interfaces independently, without monkeypatching Transformers.
_OUTPUT_CACHE_KEY = ("cache" if "cache" in CausalLMOutputWithCrossAttentions.__dataclass_fields__
                     else "past_key_values")


def cache_input_name(model):
    return "cache" if "cache" in signature(model.forward).parameters else "past_key_values"


def output_cache(output):
    if hasattr(output, "cache"):
        return output.cache
    return output.past_key_values


def _has_tokens(cache):
    if cache is None:
        return False
    if hasattr(cache, "get_seq_length"):
        # An empty DynamicCache may already have one layer per decoder block.
        return cache.get_seq_length() > 0
    return len(cache) > 0 and cache[0][0].shape[-2] > 0


class T3HuggingfaceBackend(LlamaPreTrainedModel, GenerationMixin):
    """Use the existing Llama weights with the T3 speech embeddings and head."""

    def __init__(
        self,
        config: LlamaConfig,
        llama: LlamaModel,
        *,
        speech_enc,
        speech_head,
        latents_queue=None,
        logits_queue=None,
        alignment_stream_analyzer: 'AlignmentStreamAnalyzer'=None,
    ):
        super().__init__(config)
        self.model = llama
        self.speech_enc = speech_enc
        self.speech_head = speech_head
        self._cache_key = cache_input_name(llama)
        self.alignment_stream_analyzer = alignment_stream_analyzer

    @torch.inference_mode()
    def prepare_inputs_for_generation(
        self, input_ids: torch.Tensor, decoder_cond: torch.Tensor, use_cache=True,
        past_key_values=None, cache_position=None, cache=None, **kwargs
    ):
        """Apply conditioning on every fresh sequence, including an empty cache."""
        if cache is None:
            cache = past_key_values
        if not use_cache:
            cache = None
        prefill = not _has_tokens(cache)
        inputs_embeds = self.speech_enc(input_ids if prefill else input_ids[:, -1:])
        if prefill:
            if decoder_cond.size(0) != inputs_embeds.size(0):
                decoder_cond = decoder_cond.expand(inputs_embeds.size(0), -1, -1)
            inputs_embeds = torch.cat([decoder_cond, inputs_embeds], dim=1)
        return {"inputs_embeds": inputs_embeds, self._cache_key: cache, "use_cache": use_cache}

    @torch.inference_mode()
    def forward(
        self,
        inputs_embeds: torch.Tensor,
        past_key_values=None,
        use_cache=True,
        output_attentions=False,
        output_hidden_states=True,
        return_dict=True,
        cache=None,
    ):
        if cache is None:
            cache = past_key_values
        if inputs_embeds.size(1) != 1 and _has_tokens(cache):
            raise ValueError("Cached T3 inference expects one new speech token per step")

        # Llama computes absolute RoPE positions from the number of cached tokens.
        # Its positions include the conditioning prefix, unlike T3 speech indices.
        tfmr_out = self.model(
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            **{self._cache_key: cache},
        )
        result = CausalLMOutputWithCrossAttentions(
            logits=self.speech_head(tfmr_out.last_hidden_state),
            hidden_states=tfmr_out.hidden_states,
            attentions=tfmr_out.attentions,
            **{_OUTPUT_CACHE_KEY: output_cache(tfmr_out)},
        )
        return result if return_dict else result.to_tuple()
