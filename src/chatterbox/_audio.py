"""Mono Chatterbox feature extraction with no audio framework import at startup."""
import wave
import numpy as np
from scipy import fft, signal


def mel_filters(*, sr, n_fft, n_mels, fmin=0, fmax=None):
    """Slaney triangular filters, with area normalization and float32 weights."""
    # Piecewise linear below 1 kHz and logarithmic above it.
    hz_per_mel = 200.0 / 3
    change = 1000.0 / hz_per_mel
    log_step = np.log(6.4) / 27.0

    def scale(hz):
        if hz < 1000.0:
            return hz / hz_per_mel
        return change + np.log(hz / 1000.0) / log_step

    upper = sr / 2 if fmax is None else fmax
    mel = np.linspace(scale(fmin), scale(upper), n_mels + 2)
    hz = np.where(mel < change, mel * hz_per_mel, 1000.0 * np.exp(log_step * (mel - change)))
    bins = np.fft.rfftfreq(n_fft, 1 / sr)
    weights = np.zeros((n_mels, len(bins)), dtype=np.float32)
    for i, (left, middle, right) in enumerate(zip(hz, hz[1:], hz[2:])):
        rising = (bins - left) / (middle - left)
        falling = (right - bins) / (right - middle)
        weights[i] = np.maximum(0.0, np.minimum(rising, falling))
    weights *= (2.0 / (hz[2:] - hz[:-2]))[:, None]
    return weights


def stft(y, *, n_fft, hop_length, win_length, center, pad_mode):
    """Periodic Hann window with the original center and reflect convention."""
    if center:
        y = np.pad(y, n_fft // 2, mode=pad_mode)
    frames = np.lib.stride_tricks.sliding_window_view(y, n_fft)[::hop_length]
    win = signal.windows.hann(win_length, sym=False)
    left = (n_fft - win_length) // 2
    win = np.pad(win, (left, n_fft - win_length - left))
    dtype = np.complex64 if y.dtype == np.float32 else np.complex128
    result = np.empty((len(frames), 1 + n_fft // 2), dtype=dtype)
    # Keep temporary FFT buffers bounded independently of recording duration.
    for start in range(0, len(frames), 512):
        block = slice(start, start + 512)
        result[block] = fft.rfft(frames[block] * win, axis=-1)
    return result.T


def trim(wav, *, top_db):
    """Trim to active centered 2048-sample RMS frames on a 512-sample hop."""
    padded = np.pad(wav, 1024)
    frames = np.lib.stride_tricks.sliding_window_view(np.square(padded), 2048)[::512]
    rms = np.sqrt(frames.mean(axis=1))
    db = 20.0 * np.log10(np.maximum(rms, 1e-5))
    active = np.flatnonzero(db - db.max() > -top_db)
    if not active.size:
        return wav[:0], (0, 0)
    start = int(active[0]) * 512
    end = min(len(wav), (int(active[-1]) + 1) * 512)
    return wav[start:end], (start, end)


def load_audio(path, *, sr):
    """Read the node's local PCM WAV, preserving stereo downmix before SOXR."""
    from ... import _wave_io

    try:
        waveform, rate = _wave_io.load(path)
    except (ValueError, EOFError, wave.Error) as error:
        # Retain the original file decoder for optional non-PCM input.
        try:
            import librosa
        except ImportError:
            raise ValueError("Use 16-bit PCM WAV or provide librosa for this format.") from error
        return librosa.load(path, sr=sr)
    mono = waveform.mean(dim=0).numpy()
    return resample(mono, orig_sr=rate, target_sr=sr), sr


def resample(wav, *, orig_sr, target_sr, res_type="soxr_hq"):
    if orig_sr == target_sr:
        return wav
    if res_type == "kaiser_fast":
        return _kaiser_fast(wav, orig_sr, target_sr)
    from ..._vendor.perth.resample import resample as convert
    return convert(wav, orig_sr=orig_sr, target_sr=target_sr, res_type=res_type)


def _kaiser_fast(wav, src, dst):
    """NumPy implementation of resampy 0.4.3's fast Kaiser interpolation.

    Only the standalone VoiceEncoder uses this for non-16 kHz input. See
    LICENSE-resampy and AUDIO-SOURCES.md. No filter assets or JIT required.
    """
    ratio = float(dst) / src
    scale = min(1.0, ratio)
    step = int(scale * 512)
    n = len(wav) * dst // src
    if n < 1 or step < 1:
        raise ValueError("Input is too short or sample-rate ratio is unsupported.")
    rolloff = 0.8682120388377784
    taps = rolloff * np.sinc(rolloff * np.arange(12289) / 512)
    taps *= np.kaiser(24577, 9.903224416455277)[12288:]
    taps *= scale
    delta = np.diff(taps, append=taps[-1])
    # resampy fills floor(n * ratio) samples. librosa pads to ceil length.
    output = np.zeros((len(wav) * dst + src - 1) // src, dtype=wav.dtype)
    for start in range(0, n, 16384):
        stop = min(n, start + 16384)
        time = np.arange(start, stop) * (1.0 / ratio)
        center = time.astype(np.int64)
        phase = (time - center) * scale
        part = output[start:stop]
        for direction, offset in ((-1, phase), (1, scale - phase)):
            index = offset * 512
            base = index.astype(np.int64)
            fraction = index - base
            count = (len(taps) - base) // step
            first = center if direction < 0 else center + 1
            for i in range(len(taps) // step):
                sample = first + direction * i
                ok = (sample >= 0) & (sample < len(wav)) & (i < count)
                idx = base[ok] + i * step
                part[ok] += wav[sample[ok]] * (taps[idx] + fraction[ok] * delta[idx])
    return output
