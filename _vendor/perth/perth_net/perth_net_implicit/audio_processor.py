"""Resemble AI Perth audio transforms using native PyTorch STFT and ISTFT.

The inference path has power=None, center=True, onesided=True, no
normalization and no padding other than PyTorch's reflect centering.
The original checkpoints include both windows and a phase buffer.
"""
import math
import numpy as np
import torch
from torch import nn

from .config import PerthConfig
from .utils import magphase_to_cx, cx_to_magphase


class AudioProcessor(nn.Module):
    def __init__(self, hp: PerthConfig):
        super().__init__()
        self.hp = hp
        if hp.window_fn != "hann":
            raise ValueError("Perth implicit inference requires the released Hann window.")
        self.spectrogram = nn.Module()
        self.inv_spectrogram = nn.Module()
        self.spectrogram.register_buffer("window", torch.hann_window(hp.window_size))
        self.inv_spectrogram.register_buffer("window", torch.hann_window(hp.window_size))
        # Time-stretch is used only during training. Keep its registered
        # tensor so every key in the released state dict is loaded strictly.
        self.stretch = nn.Module()
        phase = torch.linspace(0, math.pi * hp.hop_size, hp.n_fft // 2 + 1)
        self.stretch.register_buffer("phase_advance", phase[:, None])

    def signal_to_magphase(self, signal):
        if isinstance(signal, np.ndarray):
            signal = torch.from_numpy(signal.copy())
        spec = torch.stft(
            signal.float(), n_fft=self.hp.n_fft, hop_length=self.hp.hop_size,
            win_length=self.hp.window_size, window=self.spectrogram.window,
            center=True, pad_mode="reflect", normalized=False,
            onesided=True, return_complex=True,
        )
        return cx_to_magphase(self.hp, spec)

    def magphase_to_signal(self, mag, phase):
        spec = magphase_to_cx(self.hp, mag, phase)
        return torch.istft(
            spec, n_fft=self.hp.n_fft, hop_length=self.hp.hop_size,
            win_length=self.hp.window_size, window=self.inv_spectrogram.window,
            center=True, normalized=False, onesided=True,
        )
