"""Browser-side audio & camera capture helpers for Streamlit Cloud & local browsers.

Supports:
  1. Built-in Streamlit capture: st.audio_input + st.camera_input (zero extra deps).
  2. Continuous live streaming: streamlit-webrtc (optional; graceful fallback).
"""
import io
import wave
from typing import Optional, Tuple

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

try:
    from streamlit_webrtc import WebRtcMode, webrtc_streamer, RTCConfiguration
    import av  # noqa: F401
    WEBRTC_AVAILABLE = True
    WEBRTC_ERROR: Optional[str] = None
except Exception as exc:  # pragma: no cover
    WebRtcMode = None
    webrtc_streamer = None
    RTCConfiguration = None
    WEBRTC_AVAILABLE = False
    WEBRTC_ERROR = str(exc)

RTC_CONFIG = (
    RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})
    if RTCConfiguration is not None
    else None
)


def parse_wav_bytes(data: bytes) -> Tuple[np.ndarray, int]:
    """Decode WAV bytes from st.audio_input into (mono_float32_samples, sample_rate)."""
    with wave.open(io.BytesIO(data), "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sw == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32767.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483647.0
    elif sw == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw * 8}-bit")

    if n_ch > 1:
        arr = arr.reshape(-1, n_ch).mean(axis=1)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), int(sr)


def decode_camera_bytes(data: bytes) -> Tuple[Optional[np.ndarray], float]:
    """Decode image bytes from st.camera_input into (frame_rgb, brightness_0_1)."""
    if cv2 is not None:
        buf = np.frombuffer(data, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            return None, 0.0
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return rgb, float(np.mean(gray)) / 255.0

    try:
        from PIL import Image
        img = Image.open(io.BytesIO(data)).convert("RGB")
        rgb = np.asarray(img, dtype=np.uint8)
        gray = rgb.mean(axis=2)
        return rgb, float(np.mean(gray)) / 255.0
    except Exception:
        return None, 0.0


def start_browser_webrtc(key: str = "infinity-webrtc"):
    """Launch a continuous browser WebRTC audio+video stream if installed."""
    if not WEBRTC_AVAILABLE:
        return None
    return webrtc_streamer(
        key=key,
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIG,
        media_stream_constraints={"video": True, "audio": True},
        async_processing=True,
    )
