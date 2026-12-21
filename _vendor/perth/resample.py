"""Mono, float32 rate conversion for Perth watermark inference."""
import ctypes as ct
from functools import lru_cache
import math
import sys

import numpy as np


@lru_cache(maxsize=1)
def _load_soxr():
    # soxr_create defaults to interleaved float32 I/O and SOXR_HQ.
    # The soxr_oneshot shortcut would default to a lower quality.
    name = "libsoxr.so.0"
    if sys.platform == "darwin":
        from ctypes.util import find_library
        name = find_library("soxr") or "libsoxr.0.dylib"
    try:
        lib = ct.CDLL(name)
        lib.soxr_create.argtypes = [
            ct.c_double, ct.c_double, ct.c_uint, ct.POINTER(ct.c_char_p),
            ct.c_void_p, ct.c_void_p, ct.c_void_p,
        ]
        lib.soxr_create.restype = ct.c_void_p
        lib.soxr_process.argtypes = [
            ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_size_t),
            ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_size_t),
        ]
        lib.soxr_process.restype = ct.c_char_p
        lib.soxr_delete.argtypes = [ct.c_void_p]
        lib.soxr_delete.restype = None
        return lib
    except (OSError, AttributeError):
        return None


def _soxr_hq(lib, signal, src, dst):
    # Match librosa's ceil-length convention. SOXR may round down by one.
    length = (signal.size * dst + src - 1) // src
    result = np.zeros(length, dtype=np.float32)
    error = ct.c_char_p()
    stream = lib.soxr_create(src, dst, 1, ct.byref(error), None, None, None)
    if not stream:
        raise RuntimeError(f"libsoxr could not initialize: {error.value!r}")
    try:
        if error.value:
            raise RuntimeError(f"libsoxr setup failed: {error.value!r}")
        consumed = ct.c_size_t()
        produced = ct.c_size_t()
        err = lib.soxr_process(
            stream, signal.ctypes.data, signal.size, ct.byref(consumed),
            result.ctypes.data, length, ct.byref(produced),
        )
        if err or consumed.value != signal.size:
            raise RuntimeError(f"libsoxr failed to consume the input: {err!r}")
        offset = produced.value
        if offset < length:
            err = lib.soxr_process(
                stream, None, 0, None, result.ctypes.data + offset * result.itemsize,
                length - offset, ct.byref(produced),
            )
            if err or offset + produced.value < length - 1:
                raise RuntimeError(f"libsoxr failed to flush samples: {err!r}")
        return result
    finally:
        lib.soxr_delete(stream)


def resample(signal, *, orig_sr, target_sr, res_type="soxr_hq"):
    signal = np.ascontiguousarray(signal, dtype=np.float32)
    src, dst = int(orig_sr), int(target_sr)
    if signal.ndim != 1 or not signal.size or min(src, dst) < 1:
        raise ValueError("Perth requires a nonempty mono waveform and positive sample rates.")
    if src == dst:
        return signal
    if res_type == "soxr_hq":
        lib = _load_soxr()
        if lib is not None:
            return _soxr_hq(lib, signal, src, dst)
    elif res_type != "polyphase":
        raise ValueError(f"Unsupported resampling method: {res_type}")
    from scipy.signal import resample_poly
    factor = math.gcd(src, dst)
    return resample_poly(signal, dst // factor, src // factor)
