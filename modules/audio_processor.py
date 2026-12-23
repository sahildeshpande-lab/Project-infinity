"""Independent audio signal processing & FFT spectrum analysis module."""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from utils.audio_utils import compute_rms_and_peak, ensure_mono_float32, safe_normalize


@dataclass
class ProcessingResult:
    status: str  # "OK" | "WARNING" | "ERROR"
    sample_rate: int
    duration_s: float
    sample_count: int
    rms_amplitude: float
    peak_amplitude: float
    dominant_frequency_hz: float
    normalized_samples: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float32))
    freqs_hz: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    magnitudes: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    error: Optional[str] = None


class AudioProcessor:
    """Performs safe normalization, amplitude metrics, and FFT analysis."""

    def process(self, samples: np.ndarray, sample_rate: int, normalize: bool = True) -> ProcessingResult:
        """Analyze mono audio samples independently of any database schema."""
        if sample_rate is None or int(sample_rate) <= 0:
            return ProcessingResult(
                status="ERROR",
                sample_rate=0,
                duration_s=0.0,
                sample_count=0,
                rms_amplitude=0.0,
                peak_amplitude=0.0,
                dominant_frequency_hz=0.0,
                error="Invalid sample rate. Must be > 0 Hz.",
            )

        sr = int(sample_rate)
        arr = ensure_mono_float32(samples)
        if arr.size < 4:
            return ProcessingResult(
                status="ERROR",
                sample_rate=sr,
                duration_s=0.0,
                sample_count=int(arr.size),
                rms_amplitude=0.0,
                peak_amplitude=0.0,
                dominant_frequency_hz=0.0,
                error="Insufficient audio samples for FFT analysis (minimum 4 samples).",
            )

        raw_rms, raw_peak = compute_rms_and_peak(arr)
        duration_s = arr.size / float(sr)

        # Remove DC offset before FFT to avoid 0 Hz dominating quiet room recordings
        centered = arr.astype(np.float64) - float(np.mean(arr.astype(np.float64)))
        proc_samples = safe_normalize(centered.astype(np.float32)) if normalize else arr

        window = np.hanning(centered.size)
        fft_vals = np.fft.rfft(centered * window)
        freqs = np.fft.rfftfreq(centered.size, d=1.0 / sr)
        window_sum = float(np.sum(window)) or 1.0
        magnitudes = (2.0 / window_sum) * np.abs(fft_vals)

        if magnitudes.size > 1:
            # Skip DC bin (index 0) when detecting dominant frequency
            dom_idx = int(np.argmax(magnitudes[1:])) + 1
            dom_freq = float(freqs[dom_idx])
        else:
            dom_freq = 0.0

        status = "OK"
        error_msg = None
        if raw_peak < 1e-4:
            status = "WARNING"
            error_msg = "Input signal is nearly silent (peak < 0.0001)."

        return ProcessingResult(
            status=status,
            sample_rate=sr,
            duration_s=duration_s,
            sample_count=int(arr.size),
            rms_amplitude=raw_rms,
            peak_amplitude=raw_peak,
            dominant_frequency_hz=dom_freq,
            normalized_samples=proc_samples,
            freqs_hz=freqs,
            magnitudes=magnitudes,
            error=error_msg,
        )
