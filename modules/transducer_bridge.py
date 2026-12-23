"""Transducer Bridge module — safe software output interface.

POC Scope:
    Routes validated, amplitude-bounded waveforms to the laptop speaker or
    headphone output via SoundDevice.

Hardware Safety Notice:
    Do NOT connect an external electromagnetic coil directly to a laptop
    headphone jack. Any future external EM transducer integration requires a
    separately engineered, current-limited driver circuit and bench testing.
"""
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import DEFAULT_SAMPLE_RATE, MAX_SAFE_AMPLITUDE
from utils.audio_utils import compute_rms_and_peak, ensure_mono_float32

try:
    import sounddevice as sd
    _SD_IMPORT_ERROR: Optional[str] = None
except Exception as exc:  # pragma: no cover - depends on OS audio driver
    sd = None
    _SD_IMPORT_ERROR = str(exc)


@dataclass
class PlaybackReport:
    status: str  # "PLAYING" | "COMPLETED" | "STOPPED" | "ERROR"
    device_name: str
    sample_rate: int
    duration_s: float
    rms: float
    peak: float
    timestamp: str
    message: str


class TransducerBridge:
    """Validates and outputs bounded waveforms to an audio output device."""

    def __init__(self) -> None:
        self.last_report: Optional[PlaybackReport] = None

    @property
    def is_available(self) -> bool:
        return sd is not None

    def list_output_devices(self) -> Tuple[List[Dict], Optional[str]]:
        if sd is None:
            return [], f"SoundDevice / PortAudio unavailable: {_SD_IMPORT_ERROR}"
        try:
            devices = sd.query_devices()
            result = []
            for idx, dev in enumerate(devices):
                if dev.get("max_output_channels", 0) > 0:
                    result.append({
                        "index": idx,
                        "name": dev["name"],
                        "channels": int(dev["max_output_channels"]),
                        "default_sr": int(dev.get("default_samplerate", DEFAULT_SAMPLE_RATE)),
                    })
            if not result:
                return [], "No audio output devices detected."
            return result, None
        except Exception as exc:
            return [], f"Failed to query output devices: {exc}"

    def validate_waveform(self, samples: np.ndarray, sample_rate: int) -> Tuple[np.ndarray, Optional[str]]:
        """Validate shape, sample rate, finiteness, and safe peak amplitude."""
        if sample_rate is None or int(sample_rate) <= 0:
            return np.array([], dtype=np.float32), "Invalid output sample rate."
        arr = ensure_mono_float32(samples)
        if arr.size == 0:
            return arr, "Waveform is empty."
        if not np.all(np.isfinite(arr)):
            return np.array([], dtype=np.float32), "Waveform contains non-finite values (NaN/Inf)."
        peak = float(np.max(np.abs(arr)))
        if peak > MAX_SAFE_AMPLITUDE + 1e-4:
            return arr, (
                f"Waveform peak ({peak:.3f}) exceeds safe output limit "
                f"({MAX_SAFE_AMPLITUDE:.2f}). Playback blocked."
            )
        return arr, None

    def play(
        self,
        samples: np.ndarray,
        sample_rate: int,
        device_index: Optional[int] = None,
        device_name: str = "Default Output",
        blocking: bool = False,
    ) -> PlaybackReport:
        """Send validated waveform to the selected speaker/headphone device."""
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        arr, err = self.validate_waveform(samples, sample_rate)
        if err:
            report = PlaybackReport(
                status="ERROR",
                device_name=device_name,
                sample_rate=int(sample_rate) if sample_rate else 0,
                duration_s=0.0,
                rms=0.0,
                peak=0.0,
                timestamp=now_str,
                message=err,
            )
            self.last_report = report
            return report

        if sd is None:
            report = PlaybackReport(
                status="ERROR",
                device_name=device_name,
                sample_rate=int(sample_rate),
                duration_s=0.0,
                rms=0.0,
                peak=0.0,
                timestamp=now_str,
                message=f"SoundDevice / PortAudio unavailable: {_SD_IMPORT_ERROR}",
            )
            self.last_report = report
            return report

        rms, peak = compute_rms_and_peak(arr)
        duration_s = arr.size / float(sample_rate)
        try:
            sd.stop()
            sd.play(arr, samplerate=int(sample_rate), device=device_index, blocking=blocking)
            status = "COMPLETED" if blocking else "PLAYING"
            msg = f"Output {'completed' if blocking else 'started'} on {device_name} ({duration_s:.2f}s @ {sample_rate} Hz)."
            report = PlaybackReport(
                status=status,
                device_name=device_name,
                sample_rate=int(sample_rate),
                duration_s=duration_s,
                rms=rms,
                peak=peak,
                timestamp=now_str,
                message=msg,
            )
        except Exception as exc:
            report = PlaybackReport(
                status="ERROR",
                device_name=device_name,
                sample_rate=int(sample_rate),
                duration_s=duration_s,
                rms=rms,
                peak=peak,
                timestamp=now_str,
                message=f"Playback failed on {device_name}: {exc}",
            )
        self.last_report = report
        return report

    def stop(self) -> PlaybackReport:
        """Immediately halt any active audio playback."""
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if sd is not None:
            try:
                sd.stop()
            except Exception as exc:
                report = PlaybackReport(
                    status="ERROR",
                    device_name="Output",
                    sample_rate=0,
                    duration_s=0.0,
                    rms=0.0,
                    peak=0.0,
                    timestamp=now_str,
                    message=f"Failed to stop playback: {exc}",
                )
                self.last_report = report
                return report
        report = PlaybackReport(
            status="STOPPED",
            device_name=self.last_report.device_name if self.last_report else "Default Output",
            sample_rate=self.last_report.sample_rate if self.last_report else 0,
            duration_s=0.0,
            rms=0.0,
            peak=0.0,
            timestamp=now_str,
            message="Playback stopped by user.",
        )
        self.last_report = report
        return report
