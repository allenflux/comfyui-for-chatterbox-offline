"""
ComfyUI nodes for Chatterbox Multilingual TTS.
Provides voice cloning and text-to-speech synthesis with 23 language support.
"""

import os
import random
import tempfile
from contextlib import contextmanager
from copy import copy
from threading import Lock

import numpy as np
import torch
from ._wave_io import save as save_reference_wave
from ._offline_memory import check_allocation

# Supported languages for the multilingual model
SUPPORTED_LANGUAGES = {
    "ar": "Arabic",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fi": "Finnish",
    "fr": "French",
    "he": "Hebrew",
    "hi": "Hindi",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "ms": "Malay",
    "nl": "Dutch",
    "no": "Norwegian",
    "pl": "Polish",
    "pt": "Portuguese",
    "ru": "Russian",
    "sv": "Swedish",
    "sw": "Swahili",
    "tr": "Turkish",
    "zh": "Chinese",
}

# Keep one CPU model for repeated requests. Never cache a CUDA model by device.
_MODEL_CACHE = {}
_MODEL_LOCK = Lock()


@contextmanager
def _inference_model(device):
    from comfy import model_management as mm
    from comfy.model_patcher import ModelPatcher
    try:
        from .chatterbox_handler import (
            DEFAULT_MTL_MODEL_PACK_NAME,
            load_chatterbox_multilingual_tts_model,
        )
    except (ImportError, OSError) as exc:
        missing = getattr(exc, "name", None) or exc
        raise RuntimeError(
            f"ChatterboxTTS 缺少或无法加载 {missing}。请在离线镜像中预置与当前 Python、Torch "
            "和 CUDA 匹配的依赖，详见包内 OFFLINE-RUNTIME.md。"
        ) from exc

    # One cached instance owns mutable voice conditioning and attention hooks.
    # Serialize the whole request, including initial load and restoration.
    with _MODEL_LOCK:
        if "cpu" not in _MODEL_CACHE:
            _MODEL_CACHE["cpu"] = load_chatterbox_multilingual_tts_model(
                DEFAULT_MTL_MODEL_PACK_NAME, "cpu"
            )
        model = _MODEL_CACHE["cpu"]
        # The runtime wrapper and voice conditioning are not themselves Modules.
        group = torch.nn.ModuleDict({"t3": model.t3, "s3gen": model.s3gen, "ve": model.ve})
        cpu = torch.device("cpu")
        patcher = ModelPatcher(group, device, cpu)
        defaults = model.conds
        try:
            if device.type != "cpu":
                # Reserve headroom for the decoder, attention cache and vocoder.
                mm.load_models_gpu([patcher], memory_required=2 << 30, force_full_load=True)
                check_allocation(2 << 30, device, "Chatterbox decoder workspace")
            model.device = device
            if defaults is not None:
                # Generating with a user voice or a different emotion changes conds.
                # Never overwrite the cached default conditioning.
                conds = copy(defaults)
                conds.t3 = copy(defaults.t3)
                conds.gen = defaults.gen.copy()
                model.conds = conds.to(device)
            yield model
        finally:
            model.conds = defaults
            model.device = cpu
            try:
                backend = getattr(model.t3, "patched_model", None)
                if backend is not None:
                    model.t3.patched_model = None
                    model.t3.compiled = False
                    if backend.alignment_stream_analyzer is not None:
                        backend.alignment_stream_analyzer.close()
            finally:
                if patcher in mm.loaded_models():
                    mm.unload_model_and_clones(patcher)
                else:
                    # Covers partial device transfers that were never registered.
                    group.cpu()


def set_seed(seed: int, device: str):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)


class ChatterboxTTSNode:
    """
    Chatterbox Multilingual TTS Node.
    Generate speech from text with optional voice cloning from reference audio.
    Supports 23 languages including English, Korean, Japanese, Chinese, and more.
    """

    @classmethod
    def INPUT_TYPES(cls):
        # Get list of languages for dropdown
        language_list = [
            f"{code} ({name})" for code, name in sorted(SUPPORTED_LANGUAGES.items())
        ]

        return {
            "required": {
                "text": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "Hello, this is a test of the Chatterbox text to speech system.",
                        "tooltip": "Text to synthesize into speech (max 300 characters)",
                    },
                ),
                "language": (
                    language_list,
                    {
                        "default": "en (English)",
                        "tooltip": "Language for text-to-speech synthesis",
                    },
                ),
                "exaggeration": (
                    "FLOAT",
                    {
                        "default": 0.5,
                        "min": 0.25,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "Speech expressiveness (0.5=neutral, higher=more expressive, extreme values may be unstable)",
                    },
                ),
                "cfg_weight": (
                    "FLOAT",
                    {
                        "default": 0.5,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "CFG/Pace weight. Set to 0 for language transfer to reduce accent from reference audio.",
                    },
                ),
                "temperature": (
                    "FLOAT",
                    {
                        "default": 0.8,
                        "min": 0.05,
                        "max": 5.0,
                        "step": 0.05,
                        "tooltip": "Randomness in generation (higher=more varied)",
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 0xFFFFFFFF,
                        "tooltip": "Random seed (0 for random generation)",
                    },
                ),
            },
            "optional": {
                "reference_audio": (
                    "AUDIO",
                    {
                        "tooltip": "Optional reference audio for voice cloning. If not provided, uses default voice.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "generate"
    CATEGORY = "audio/tts"
    DESCRIPTION = "Generate speech from text using Chatterbox Multilingual TTS. Supports 23 languages and optional voice cloning."

    def generate(
        self,
        text,
        language,
        exaggeration,
        cfg_weight,
        temperature,
        seed,
        reference_audio=None,
    ):
        # Extract language code from selection (e.g., "en (English)" -> "en")
        language_code = language.split(" ")[0]

        from comfy.model_management import get_torch_device
        device = get_torch_device()

        # Handle reference audio
        audio_prompt_path = None

        try:
            if reference_audio is not None:
                # ComfyUI AUDIO format: {"waveform": tensor, "sample_rate": int}
                waveform = reference_audio["waveform"]
                sample_rate = reference_audio["sample_rate"]

                # Save to temp file for the model
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                    audio_prompt_path = temp_file.name

                # Ensure waveform is in correct format [channels, samples]
                if waveform.dim() == 3:
                    waveform = waveform.squeeze(0)  # Remove batch dimension

                check_allocation(waveform.numel() * 24, "cpu", "Chatterbox reference WAV")
                save_reference_wave(audio_prompt_path, waveform, sample_rate)

            # Truncate text to max length
            text = text[:300]

            print("[Chatterbox] Generating audio")
            print(
                f"[Chatterbox] Language: {language_code}, Exaggeration: {exaggeration}, CFG: {cfg_weight}"
            )

            if audio_prompt_path:
                print("[Chatterbox] Using reference audio for voice cloning")
            else:
                print("[Chatterbox] Using default voice")

            # Generate audio
            with _inference_model(device) as model:
                if seed != 0:
                    set_seed(seed, device.type)
                wav = model.generate(
                    text,
                    language_id=language_code,
                    audio_prompt_path=audio_prompt_path,
                    exaggeration=exaggeration,
                    cfg_weight=cfg_weight,
                    temperature=temperature,
                ).detach().cpu()
                sample_rate = model.sr

            print("[Chatterbox] Audio generation complete.")

            # Convert to ComfyUI AUDIO format
            # wav shape: [1, samples], model.sr is sample rate
            if wav.dim() == 1:
                wav = wav.unsqueeze(0)  # [samples] -> [1, samples]

            # Add batch dimension: [channels, samples] -> [batch, channels, samples]
            wav = wav.unsqueeze(0)

            return ({"waveform": wav, "sample_rate": sample_rate},)

        finally:
            # Clean up temp file
            if audio_prompt_path is not None:
                try:
                    os.unlink(audio_prompt_path)
                except FileNotFoundError:
                    pass


# Node registration for ComfyUI
NODE_CLASS_MAPPINGS = {
    "ChatterboxTTS": ChatterboxTTSNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ChatterboxTTS": "Chatterbox TTS (Multilingual)",
}
