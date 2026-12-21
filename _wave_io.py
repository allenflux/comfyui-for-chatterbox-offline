"""Local PCM WAV exchange for ComfyUI reference audio."""
import wave
import numpy as np
import torch


def save(path, tensor, sample_rate):
    audio = tensor.detach().cpu().float()
    if audio.ndim == 1:
        audio = audio[None, :]
    if audio.ndim != 2:
        raise ValueError("参考音频只支持单条音频，期望形状为 [声道, 采样点]。")
    pcm = np.rint(audio.T.numpy() * 32768).clip(-32768,32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(audio.size(0))
        f.setsampwidth(2)
        f.setframerate(int(sample_rate))
        f.writeframes(pcm.tobytes())

def load(path):
    with wave.open(str(path), "rb") as f:
        if f.getsampwidth()!=2:
            raise ValueError("请提供 16 位 PCM WAV 参考音频。")
        pcm = np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").reshape(-1,f.getnchannels())
        return torch.from_numpy(pcm.T.astype(np.float32)/32768),f.getframerate()
