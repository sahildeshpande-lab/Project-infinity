"""Configurable waveform generator using NumPy and SciPy."""
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import signal as sp_signal

from config import (
    DEFAULT_AMPLITUDE,
    DEFAULT_FREQUENCY_HZ,
    DEFAULT_GEN_DURATION,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_WAVEFORM,
    FADE_DURATION_S,
    GENERATED_DIR,
    MAX_FREQUENCY_HZ,
    MAX_GEN_DURATION,
    MAX_SAFE_AMPLITUDE,
    MIN_AMPLITUDE,
    MIN_FREQUENCY_HZ,
    MIN_GEN_DURATION,
    SUPPORTED_WAVEFORMS,
)
from utils.audio_utils import apply_fade, compute_rms_and_peak, samples_to_wav_bytes, save_wav_file


@dataclass
class GeneratedSignal:
    waveform: str
    frequency_hz: float
    amplitude: float
    duration_s: float
    sample_rate: int
    samples: np.ndarray
    rms: float
    peak: float
    created_at: str
    wav_bytes: bytes


class SignalGenerator:
    """Generates bounded Sine, Square, and Triangle audio waveforms."""

    def validate(
        self,
        waveform: str,
        frequency_hz: float,
        amplitude: float,
        duration_s: float,
        sample_rate: int,
    ) -> Optional[str]:
        """Return an error string if parameters are invalid or unsafe, else None."""
        if waveform not in SUPPORTED_WAVEFORMS:
            return f"Unsupported waveform '{waveform}'. Choose from {SUPPORTED_WAVEFORMS}."
        if sample_rate <= 0:
            return "Sample rate must be greater than 0 Hz."
        nyquist = sample_rate / 2.0
        if frequency_hz < MIN_FREQUENCY_HZ or frequency_hz > min(MAX_FREQUENCY_HZ, nyquist * 0.95):
            return (
                f"Frequency {frequency_hz:.1f} Hz is out of safe range "
                f"({MIN_FREQUENCY_HZ:.0f}–{min(MAX_FREQUENCY_HZ, nyquist * 0.95):.0f} Hz for {sample_rate} Hz)."
            )
        if amplitude < MIN_AMPLITUDE or amplitude > MAX_SAFE_AMPLITUDE:
            return (
                f"Amplitude {amplitude:.2f} exceeds safe limit "
                f"({MIN_AMPLITUDE:.2f}–{MAX_SAFE_AMPLITUDE:.2f})."
            )
        if duration_s < MIN_GEN_DURATION or duration_s > MAX_GEN_DURATION:
            return f"Duration {duration_s:.2f} s must be between {MIN_GEN_DURATION} and {MAX_GEN_DURATION} s."
        return None

    def generate(
        self,
        waveform: str = DEFAULT_WAVEFORM,
        frequency_hz: float = DEFAULT_FREQUENCY_HZ,
        amplitude: float = DEFAULT_AMPLITUDE,
        duration_s: float = DEFAULT_GEN_DURATION,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        apply_edge_fade: bool = True,
    ) -> GeneratedSignal:
        """Generate a validated, bounded waveform and its WAV representation."""
        err = self.validate(waveform, frequency_hz, amplitude, duration_s, sample_rate)
        if err:
            raise ValueError(err)

        sr = int(sample_rate)
        n_samples = int(round(duration_s * sr))
        t = np.arange(n_samples, dtype=np.float64) / float(sr)
        phase = 2.0 * np.pi * float(frequency_hz) * t

        if waveform == "Sine":
            raw = np.sin(phase)
        elif waveform == "Square":
            raw = sp_signal.square(phase)
        elif waveform == "Triangle":
            raw = sp_signal.sawtooth(phase, width=0.5)
        else:  # pragma: no cover - guarded by validate()
            raise ValueError(f"Unsupported waveform: {waveform}")

        samples = (raw * float(amplitude)).astype(np.float32)
        if apply_edge_fade:
            samples = apply_fade(samples, sr, fade_s=FADE_DURATION_S)

        rms, peak = compute_rms_and_peak(samples)
        wav_bytes = samples_to_wav_bytes(samples, sr)
        return GeneratedSignal(
            waveform=waveform,
            frequency_hz=float(frequency_hz),
            amplitude=float(amplitude),
            duration_s=samples.size / float(sr),
            sample_rate=sr,
            samples=samples,
            rms=rms,
            peak=peak,
            created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            wav_bytes=wav_bytes,
        )

    @staticmethod
    def save_signal(sig: GeneratedSignal, filename: Optional[str] = None) -> Path:
        if filename is None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{sig.waveform.lower()}_{int(sig.frequency_hz)}hz_{stamp}.wav"
        return save_wav_file(sig.samples, sig.sample_rate, GENERATED_DIR / filename)
