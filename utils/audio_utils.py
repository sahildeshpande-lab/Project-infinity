"""Shared audio conversion, validation, and WAV I/O helpers."""
import io
import wave
from pathlib import Path
from typing import Tuple

import numpy as np


def ensure_mono_float32(samples: np.ndarray) -> np.ndarray:
    """Convert any audio array to a 1-D finite float32 array."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1)
    elif arr.ndim != 1:
        arr = arr.reshape(-1)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def safe_normalize(samples: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    """Normalize audio safely without dividing by zero or amplifying pure silence."""
    arr = ensure_mono_float32(samples)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak < 1e-7:
        return arr.copy()
    return (arr / peak) * float(target_peak)


def compute_rms_and_peak(samples: np.ndarray) -> Tuple[float, float]:
    """Return (rms_amplitude, peak_amplitude) for a signal."""
    arr = ensure_mono_float32(samples)
    if arr.size == 0:
        return 0.0, 0.0
    rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
    peak = float(np.max(np.abs(arr)))
    return rms, peak


def apply_fade(samples: np.ndarray, sample_rate: int, fade_s: float = 0.015) -> np.ndarray:
    """Apply linear fade-in and fade-out ramps to prevent speaker clicks."""
    arr = ensure_mono_float32(samples).copy()
    fade_n = min(int(sample_rate * fade_s), arr.size // 2)
    if fade_n > 1:
        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        arr[:fade_n] *= ramp
        arr[-fade_n:] *= ramp[::-1]
    return arr


def samples_to_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    """Encode mono float audio [-1, 1] into 16-bit PCM WAV bytes."""
    arr = ensure_mono_float32(samples)
    clipped = np.clip(arr, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def save_wav_file(samples: np.ndarray, sample_rate: int, path: Path) -> Path:
    """Write mono float audio as a 16-bit PCM WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(samples_to_wav_bytes(samples, sample_rate))
    return path
