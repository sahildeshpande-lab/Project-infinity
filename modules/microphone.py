"""Microphone audio capture module using SoundDevice."""
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import threading

import numpy as np

from config import DEFAULT_RECORD_DURATION, DEFAULT_SAMPLE_RATE, RECORDINGS_DIR
from utils.audio_utils import compute_rms_and_peak, ensure_mono_float32, save_wav_file

try:
    import sounddevice as sd
    _SD_IMPORT_ERROR: Optional[str] = None
except Exception as exc:  # pragma: no cover - depends on OS audio driver
    sd = None
    _SD_IMPORT_ERROR = str(exc)


@dataclass
class RecordingResult:
    samples: np.ndarray
    sample_rate: int
    duration_s: float
    sample_count: int
    rms: float
    peak: float
    device_name: str
    captured_at: str
    status: str = "OK"
    error: Optional[str] = None


class MicrophoneManager:
    """Lists audio input devices and captures audio with clean error handling."""

    def __init__(self) -> None:
        self._stream = None
        self._buffer: List[np.ndarray] = []
        self._lock = threading.Lock()
        self._stream_sr: int = DEFAULT_SAMPLE_RATE
        self._stream_device_name: str = ""
        self._total_samples: int = 0
        self._is_recording: bool = False

    @property
    def is_available(self) -> bool:
        return sd is not None

    @property
    def unavailable_reason(self) -> Optional[str]:
        return _SD_IMPORT_ERROR

    @property
    def is_recording(self) -> bool:
        return self._is_recording

    def list_input_devices(self) -> Tuple[List[Dict], Optional[str]]:
        """Return (devices, error_message) for all available audio input devices."""
        if sd is None:
            return [], f"SoundDevice / PortAudio unavailable: {_SD_IMPORT_ERROR}"
        try:
            devices = sd.query_devices()
            result = []
            for idx, dev in enumerate(devices):
                if dev.get("max_input_channels", 0) > 0:
                    result.append({
                        "index": idx,
                        "name": dev["name"],
                        "channels": int(dev["max_input_channels"]),
                        "default_sr": int(dev.get("default_samplerate", DEFAULT_SAMPLE_RATE)),
                    })
            if not result:
                return [], "No audio input devices detected."
            return result, None
        except Exception as exc:
            return [], f"Failed to query input devices: {exc}"

    def record(
        self,
        duration_s: float = DEFAULT_RECORD_DURATION,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        device_index: Optional[int] = None,
        device_name: str = "Default Microphone",
    ) -> RecordingResult:
        """Record a fixed-duration mono clip from the selected microphone."""
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if sd is None:
            return RecordingResult(
                samples=np.array([], dtype=np.float32),
                sample_rate=sample_rate,
                duration_s=0.0,
                sample_count=0,
                rms=0.0,
                peak=0.0,
                device_name=device_name,
                captured_at=now_str,
                status="ERROR",
                error=f"SoundDevice / PortAudio unavailable: {_SD_IMPORT_ERROR}",
            )

        duration_s = float(max(0.2, min(30.0, duration_s)))
        sample_rate = int(sample_rate)
        frames = int(round(duration_s * sample_rate))

        try:
            raw = sd.rec(
                frames,
                samplerate=sample_rate,
                channels=1,
                dtype="float32",
                device=device_index,
                blocking=True,
            )
            samples = ensure_mono_float32(raw)
            rms, peak = compute_rms_and_peak(samples)
            actual_dur = samples.size / float(sample_rate) if sample_rate > 0 else 0.0
            return RecordingResult(
                samples=samples,
                sample_rate=sample_rate,
                duration_s=actual_dur,
                sample_count=int(samples.size),
                rms=rms,
                peak=peak,
                device_name=device_name,
                captured_at=now_str,
                status="OK",
            )
        except Exception as exc:
            return RecordingResult(
                samples=np.array([], dtype=np.float32),
                sample_rate=sample_rate,
                duration_s=0.0,
                sample_count=0,
                rms=0.0,
                peak=0.0,
                device_name=device_name,
                captured_at=now_str,
                status="ERROR",
                error=f"Microphone recording failed: {exc}",
            )

    def start_stream(
        self,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        device_index: Optional[int] = None,
        device_name: str = "Default Microphone",
    ) -> Tuple[bool, Optional[str]]:
        """Start a non-blocking InputStream so the user can stop capture manually."""
        if sd is None:
            return False, f"SoundDevice / PortAudio unavailable: {_SD_IMPORT_ERROR}"
        if self._is_recording:
            return False, "Recording is already active."

        self._buffer = []
        self._total_samples = 0
        self._stream_sr = int(sample_rate)
        self._stream_device_name = device_name

        def _callback(indata, frames, time_info, status):
            chunk = indata[:, 0].copy()
            with self._lock:
                self._buffer.append(chunk)
                self._total_samples += chunk.size

        try:
            self._stream = sd.InputStream(
                samplerate=self._stream_sr,
                channels=1,
                dtype="float32",
                device=device_index,
                callback=_callback,
            )
            self._stream.start()
            self._is_recording = True
            return True, None
        except Exception as exc:
            self._stream = None
            self._is_recording = False
            return False, f"Failed to start microphone stream: {exc}"

    def get_live_snapshot(self, window_s: float = 2.0) -> Dict:
        """Thread-safely return recent audio samples and live stats while streaming."""
        max_samples = max(1, int(round(self._stream_sr * float(window_s))))
        with self._lock:
            total_samples = self._total_samples
            chunks = []
            collected = 0
            for chunk in reversed(self._buffer):
                chunks.append(chunk)
                collected += chunk.size
                if collected >= max_samples:
                    break
        if chunks:
            recent = ensure_mono_float32(np.concatenate(list(reversed(chunks))))
            if recent.size > max_samples:
                recent = recent[-max_samples:]
        else:
            recent = np.array([], dtype=np.float32)

        rms, peak = compute_rms_and_peak(recent)
        elapsed_s = total_samples / float(self._stream_sr) if self._stream_sr > 0 else 0.0
        return {
            "samples": recent,
            "sample_rate": self._stream_sr,
            "elapsed_s": elapsed_s,
            "total_samples": total_samples,
            "rms": rms,
            "peak": peak,
            "device_name": self._stream_device_name,
        }

    def stop_stream(self) -> RecordingResult:
        """Stop an active InputStream and return the captured audio."""
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self._is_recording = False

        with self._lock:
            if self._buffer:
                samples = ensure_mono_float32(np.concatenate(self._buffer))
            else:
                samples = np.array([], dtype=np.float32)
            self._buffer = []

        if samples.size == 0:
            return RecordingResult(
                samples=samples,
                sample_rate=self._stream_sr,
                duration_s=0.0,
                sample_count=0,
                rms=0.0,
                peak=0.0,
                device_name=self._stream_device_name,
                captured_at=now_str,
                status="ERROR",
                error="No audio frames were captured.",
            )

        rms, peak = compute_rms_and_peak(samples)
        return RecordingResult(
            samples=samples,
            sample_rate=self._stream_sr,
            duration_s=samples.size / float(self._stream_sr),
            sample_count=int(samples.size),
            rms=rms,
            peak=peak,
            device_name=self._stream_device_name,
            captured_at=now_str,
            status="OK",
        )

    @staticmethod
    def save_recording(samples: np.ndarray, sample_rate: int, filename: Optional[str] = None) -> Path:
        if filename is None:
            filename = f"mic_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
        return save_wav_file(samples, sample_rate, RECORDINGS_DIR / filename)
