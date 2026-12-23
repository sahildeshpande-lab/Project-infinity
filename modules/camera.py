"""Real-time laptop webcam capture module using OpenCV."""
import base64
import time
from typing import Optional, Tuple

import numpy as np

try:
    import cv2
    _CV2_IMPORT_ERROR: Optional[str] = None
except Exception as exc:  # pragma: no cover - depends on environment
    cv2 = None
    _CV2_IMPORT_ERROR = str(exc)


class CameraManager:
    """Manages a persistent OpenCV webcam handle with clean release."""

    def __init__(self) -> None:
        self._cap = None
        self._active: bool = False
        self._index: int = 0
        self._prev_gray: Optional[np.ndarray] = None
        self._last_ts: float = 0.0
        self._fps: float = 0.0
        self._last_error: Optional[str] = None

    @property
    def is_available(self) -> bool:
        return cv2 is not None

    @property
    def unavailable_reason(self) -> Optional[str]:
        return _CV2_IMPORT_ERROR

    @property
    def is_active(self) -> bool:
        return self._active and self._cap is not None

    def start(self, camera_index: int = 0) -> Tuple[bool, Optional[str]]:
        if cv2 is None:
            return False, f"OpenCV unavailable: {_CV2_IMPORT_ERROR}"
        if self._active and self._cap is not None and self._index == int(camera_index):
            return True, None
        self.stop()
        try:
            cap = cv2.VideoCapture(int(camera_index))
            if not cap.isOpened():
                cap.release()
                self._last_error = f"Could not open Camera {camera_index}. Try Camera Index 0 or check webcam permissions."
                return False, self._last_error
            self._cap = cap
            self._index = int(camera_index)
            self._active = True
            self._prev_gray = None
            self._last_ts = time.perf_counter()
            self._fps = 0.0
            self._last_error = None
            return True, None
        except Exception as exc:
            self.stop()
            self._last_error = f"Failed to start camera: {exc}"
            return False, self._last_error

    def read_frame(self) -> Tuple[Optional[np.ndarray], float, float, float, Optional[str]]:
        """Return (frame_rgb, fps, brightness_0_1, motion_0_1, error)."""
        if not self.is_active:
            return None, 0.0, 0.0, 0.0, self._last_error or "Camera is not active."
        try:
            ok, bgr = self._cap.read()
            if not ok or bgr is None:
                return None, 0.0, 0.0, 0.0, "Failed to read frame from webcam."

            now = time.perf_counter()
            dt = now - self._last_ts
            self._last_ts = now
            if dt > 1e-4:
                inst_fps = 1.0 / dt
                self._fps = inst_fps if self._fps == 0.0 else (0.7 * self._fps + 0.3 * inst_fps)

            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            brightness = float(np.mean(gray)) / 255.0
            if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
                diff = cv2.absdiff(gray, self._prev_gray)
                motion = float(np.mean(diff)) / 255.0
            else:
                motion = 0.0
            self._prev_gray = gray

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return rgb, float(self._fps), brightness, motion, None
        except Exception as exc:
            return None, 0.0, 0.0, 0.0, f"Camera read error: {exc}"

    def stop(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self._active = False
        self._prev_gray = None
        self._fps = 0.0

    @staticmethod
    def frame_to_b64_jpeg(frame_rgb: np.ndarray, quality: int = 75) -> Optional[str]:
        if cv2 is None or frame_rgb is None:
            return None
        bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            return None
        return base64.b64encode(buf.tobytes()).decode("ascii")
