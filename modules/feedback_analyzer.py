"""Acoustic feedback comparison module (generated signal vs. microphone capture)."""
from dataclasses import dataclass
from typing import Optional

import numpy as np

from modules.audio_processor import AudioProcessor, ProcessingResult
from utils.audio_utils import ensure_mono_float32


@dataclass
class FeedbackResult:
    status: str  # "OK" | "WEAK_SIGNAL" | "ERROR"
    generated_freq_hz: float
    detected_freq_hz: float
    generated_amplitude: float
    feedback_rms: float
    feedback_peak: float
    freq_difference_hz: float
    spectral_similarity: float  # 0.0 to 1.0 (cosine similarity of interpolated FFT magnitudes)
    note: str
    gen_proc: Optional[ProcessingResult] = None
    fb_proc: Optional[ProcessingResult] = None
    error: Optional[str] = None


class FeedbackAnalyzer:
    """Compares a generated waveform against a recorded acoustic feedback clip."""

    def __init__(self, processor: Optional[AudioProcessor] = None) -> None:
        self.processor = processor or AudioProcessor()

    def analyze(
        self,
        generated_samples: np.ndarray,
        generated_freq_hz: float,
        generated_amplitude: float,
        feedback_samples: np.ndarray,
        sample_rate: int,
    ) -> FeedbackResult:
        gen_arr = ensure_mono_float32(generated_samples)
        fb_arr = ensure_mono_float32(feedback_samples)

        if gen_arr.size < 4 or fb_arr.size < 4:
            return FeedbackResult(
                status="ERROR",
                generated_freq_hz=float(generated_freq_hz),
                detected_freq_hz=0.0,
                generated_amplitude=float(generated_amplitude),
                feedback_rms=0.0,
                feedback_peak=0.0,
                freq_difference_hz=0.0,
                spectral_similarity=0.0,
                note="Insufficient audio data for feedback comparison.",
                error="Both generated and feedback clips must contain at least 4 samples.",
            )

        gen_proc = self.processor.process(gen_arr, sample_rate, normalize=True)
        fb_proc = self.processor.process(fb_arr, sample_rate, normalize=True)

        if fb_proc.status == "ERROR":
            return FeedbackResult(
                status="ERROR",
                generated_freq_hz=float(generated_freq_hz),
                detected_freq_hz=0.0,
                generated_amplitude=float(generated_amplitude),
                feedback_rms=0.0,
                feedback_peak=0.0,
                freq_difference_hz=0.0,
                spectral_similarity=0.0,
                note="Feedback processing failed.",
                gen_proc=gen_proc,
                fb_proc=fb_proc,
                error=fb_proc.error,
            )

        freq_diff = abs(float(fb_proc.dominant_frequency_hz) - float(generated_freq_hz))

        # Compute spectral magnitude cosine similarity on a common frequency grid
        f_max = min(sample_rate / 2.0, max(2000.0, float(generated_freq_hz) * 4.0))
        common_f = np.linspace(20.0, f_max, 512)
        g_spec = np.interp(common_f, gen_proc.freqs_hz, gen_proc.magnitudes)
        f_spec = np.interp(common_f, fb_proc.freqs_hz, fb_proc.magnitudes)
        denom = float(np.linalg.norm(g_spec) * np.linalg.norm(f_spec))
        similarity = float(np.dot(g_spec, f_spec) / denom) if denom > 1e-12 else 0.0
        similarity = max(0.0, min(1.0, similarity))

        if fb_proc.peak_amplitude < 0.005:
            status = "WEAK_SIGNAL"
            note = (
                "Feedback recording is very quiet. Raise speaker volume, move closer to the "
                "microphone, or reduce room distance. Room acoustics, speaker bass limits, "
                "and background noise strongly affect similarity."
            )
        else:
            status = "OK"
            if freq_diff <= 5.0:
                note = (
                    f"Dominant feedback pitch is within {freq_diff:.1f} Hz of the generated tone. "
                    "Minor differences are expected due to room acoustics, mic placement, "
                    "speaker frequency response, and ambient noise."
                )
            else:
                note = (
                    f"Detected pitch differs by {freq_diff:.1f} Hz. Room reflections, background "
                    "noise, speaker limitations (especially below ~150 Hz), or mic placement "
                    "may have dominated the recording."
                )

        return FeedbackResult(
            status=status,
            generated_freq_hz=float(generated_freq_hz),
            detected_freq_hz=float(fb_proc.dominant_frequency_hz),
            generated_amplitude=float(generated_amplitude),
            feedback_rms=float(fb_proc.rms_amplitude),
            feedback_peak=float(fb_proc.peak_amplitude),
            freq_difference_hz=freq_diff,
            spectral_similarity=similarity,
            note=note,
            gen_proc=gen_proc,
            fb_proc=fb_proc,
        )
