"""PROJECT INFINITY – SIGNAL PROCESSING ENGINE (Streamlit POC).

Software-only Proof of Concept for microphone capture, FFT signal analysis,
waveform generation, safe speaker playback, and acoustic feedback comparison.
"""
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import (
    APP_SUBTITLE,
    APP_TITLE,
    DEFAULT_AMPLITUDE,
    DEFAULT_FREQUENCY_HZ,
    DEFAULT_GEN_DURATION,
    DEFAULT_RECORD_DURATION,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_WAVEFORM,
    MAX_FREQUENCY_HZ,
    MAX_GEN_DURATION,
    MAX_RECORD_DURATION,
    MAX_SAFE_AMPLITUDE,
    MIN_AMPLITUDE,
    MIN_FREQUENCY_HZ,
    MIN_GEN_DURATION,
    MIN_RECORD_DURATION,
    SUPPORTED_SAMPLE_RATES,
    SUPPORTED_WAVEFORMS,
)
from modules.audio_processor import AudioProcessor, ProcessingResult
from modules.browser_capture import (
    WEBRTC_AVAILABLE,
    WEBRTC_ERROR,
    decode_camera_bytes,
    parse_wav_bytes,
    start_browser_webrtc,
)
from modules.camera import CameraManager
from modules.cartesian_data import CartesianDataStore
from modules.feedback_analyzer import FeedbackAnalyzer, FeedbackResult
from modules.logger import SystemLogger
from modules.microphone import MicrophoneManager, RecordingResult
from modules.signal_generator import GeneratedSignal, SignalGenerator
from modules.transducer_bridge import TransducerBridge
from utils.audio_utils import samples_to_wav_bytes

st.set_page_config(page_title=APP_TITLE, layout="wide", initial_sidebar_state="expanded")

CUSTOM_CSS = """
<style>
.stApp {
    background-color: #0b1220;
    color: #e5e7eb;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b1428 0%, #091020 100%);
    border-right: 1px solid rgba(56, 189, 248, 0.20);
}
.nav-brand {
    display: flex;
    align-items: center;
    gap: 11px;
    padding: 12px 12px;
    border-radius: 12px;
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.14), rgba(59, 130, 246, 0.06));
    border: 1px solid rgba(56, 189, 248, 0.28);
    margin-bottom: 14px;
}
.nav-logo {
    width: 38px;
    height: 38px;
    border-radius: 10px;
    background: linear-gradient(135deg, #0284c7, #38bdf8);
    color: #06101f;
    font-size: 22px;
    font-weight: 900;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    box-shadow: 0 0 14px rgba(56, 189, 248, 0.45);
}
.nav-title {
    font-size: 14px;
    font-weight: 800;
    color: #f8fafc;
    letter-spacing: 0.05em;
    line-height: 1.2;
}
.nav-sub {
    font-size: 11px;
    color: #7dd3fc;
    margin-top: 2px;
}
.nav-section-lbl {
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.10em;
    color: #64748b;
    text-transform: uppercase;
    margin: 4px 2px 8px 2px;
}
/* Sleek pill navigation replacing default radio circles */
[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 6px;
}
[data-testid="stSidebar"] div[role="radiogroup"] > label {
    display: flex;
    align-items: center;
    width: 100%;
    padding: 9px 12px;
    border-radius: 10px;
    border: 1px solid transparent;
    background: rgba(15, 23, 42, 0.35);
    transition: all 0.15s ease;
    cursor: pointer;
    margin: 0 !important;
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    background: rgba(56, 189, 248, 0.10);
    border-color: rgba(56, 189, 248, 0.25);
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background: linear-gradient(90deg, rgba(56, 189, 248, 0.22), rgba(37, 99, 235, 0.10));
    border: 1px solid rgba(56, 189, 248, 0.45);
    border-left: 3px solid #38bdf8;
    box-shadow: 0 2px 10px rgba(56, 189, 248, 0.12);
}
[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child,
[data-testid="stSidebar"] div[role="radiogroup"] > label input[type="radio"] {
    display: none !important;
}
[data-testid="stSidebar"] div[role="radiogroup"] > label p {
    font-size: 13px !important;
    font-weight: 600 !important;
    color: #cbd5e1 !important;
    margin: 0 !important;
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
    color: #f8fafc !important;
    font-weight: 700 !important;
}
.sys-status-card {
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(56, 189, 248, 0.20);
    border-radius: 12px;
    padding: 12px 12px 10px 12px;
    margin-top: 10px;
}
.sys-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 5px 0;
    border-bottom: 1px solid rgba(148, 163, 184, 0.10);
    font-size: 12px;
    color: #94a3b8;
}
.sys-row:last-child { border-bottom: none; }
.sys-pill {
    font-size: 10px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
    letter-spacing: 0.03em;
}
.sys-pill.ok { background: rgba(16, 185, 129, 0.18); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.45); }
.sys-pill.live { background: rgba(239, 68, 68, 0.18); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.55); }
.sys-pill.warn { background: rgba(245, 158, 11, 0.16); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.42); }
.sys-pill.idle { background: rgba(56, 189, 248, 0.14); color: #7dd3fc; border: 1px solid rgba(56, 189, 248, 0.35); }
.nav-footer {
    margin-top: 14px;
    text-align: center;
    font-size: 10px;
    letter-spacing: 0.14em;
    color: #475569;
    font-weight: 700;
}
.metric-card {
    background: #111c32;
    border: 1px solid #1e3a5f;
    border-radius: 10px;
    padding: 14px 16px;
    min-height: 92px;
}
.metric-label {
    font-size: 12px;
    color: #93c5fd;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
.metric-value {
    font-size: 22px;
    font-weight: 700;
    color: #f8fafc;
    margin-top: 6px;
}
.metric-sub {
    font-size: 11px;
    color: #94a3b8;
    margin-top: 2px;
}
.status-banner {
    background: #111c32;
    border-left: 4px solid #3b82f6;
    border-radius: 6px;
    padding: 10px 14px;
    margin-bottom: 12px;
    font-size: 13px;
    color: #dbeafe;
}
.safety-box {
    background: rgba(245, 158, 11, 0.12);
    border: 1px solid rgba(245, 158, 11, 0.45);
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 13px;
    color: #fde68a;
}
.live-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(239, 68, 68, 0.16);
    border: 1px solid rgba(239, 68, 68, 0.65);
    color: #fecaca;
    font-size: 13px;
    font-weight: 700;
    padding: 6px 14px;
    border-radius: 999px;
    letter-spacing: 0.04em;
}
.live-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: #ef4444;
    box-shadow: 0 0 10px #ef4444;
}
.level-bar-bg {
    width: 100%;
    height: 10px;
    background: #1e293b;
    border-radius: 999px;
    overflow: hidden;
    margin: 6px 0 10px 0;
}
.level-bar-fill {
    height: 100%;
    background: linear-gradient(90deg, #38bdf8, #22c55e, #facc15, #ef4444);
    border-radius: 999px;
}
</style>
"""


def init_session() -> None:
    if "logger" not in st.session_state:
        st.session_state.logger = SystemLogger()
    if "mic" not in st.session_state:
        st.session_state.mic = MicrophoneManager()
    if "camera" not in st.session_state:
        st.session_state.camera = CameraManager()
    if "processor" not in st.session_state:
        st.session_state.processor = AudioProcessor()
    if "store" not in st.session_state:
        st.session_state.store = CartesianDataStore()
    if "generator" not in st.session_state:
        st.session_state.generator = SignalGenerator()
    if "bridge" not in st.session_state:
        st.session_state.bridge = TransducerBridge()
    if "analyzer" not in st.session_state:
        st.session_state.analyzer = FeedbackAnalyzer(st.session_state.processor)

    defaults = {
        "mic_status": "IDLE",
        "processing_status": "IDLE",
        "feedback_status": "NOT RUN",
        "last_recording": None,       # RecordingResult
        "last_processing": None,      # ProcessingResult
        "last_generated": None,       # GeneratedSignal
        "last_feedback_rec": None,    # RecordingResult
        "last_feedback_res": None,    # FeedbackResult
        "selected_in_idx": None,
        "selected_in_name": "Default Microphone",
        "selected_out_idx": None,
        "selected_out_name": "Default Output",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _metric_card(label: str, value: str, sub: str = "") -> str:
    return (
        f'<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-sub">{sub}</div>'
        f'</div>'
    )


def _downsample_xy(samples: np.ndarray, sample_rate: int, max_points: int = 2500):
    if samples.size <= max_points:
        t = np.arange(samples.size, dtype=np.float64) / float(sample_rate)
        return t, samples
    step = max(1, samples.size // max_points)
    y = samples[::step]
    t = (np.arange(y.size, dtype=np.float64) * step) / float(sample_rate)
    return t, y


def plot_waveform(samples: np.ndarray, sample_rate: int, title: str, color: str = "#38bdf8", max_s: Optional[float] = None) -> go.Figure:
    arr = samples
    if max_s is not None:
        arr = samples[: int(sample_rate * max_s)]
    t, y = _downsample_xy(arr, sample_rate)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=y, mode="lines", line=dict(color=color, width=1.4), name="Amplitude"))
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#e2e8f0")),
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0b1220",
        margin=dict(l=45, r=20, t=40, b=40),
        xaxis_title="Time (s)",
        yaxis_title="Amplitude",
        height=290,
    )
    return fig


def plot_spectrum(freqs: np.ndarray, mags: np.ndarray, title: str, max_freq: float = 2000.0, color: str = "#60a5fa") -> go.Figure:
    mask = freqs <= max_freq
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=freqs[mask],
            y=mags[mask],
            mode="lines",
            fill="tozeroy",
            line=dict(color=color, width=1.6),
            name="Magnitude",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#e2e8f0")),
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0b1220",
        margin=dict(l=45, r=20, t=40, b=40),
        xaxis_title="Frequency (Hz)",
        yaxis_title="Magnitude",
        height=290,
    )
    return fig


def _select_input_device(mic: MicrophoneManager, key_prefix: str = "in"):
    devices, err = mic.list_input_devices()
    if err:
        st.warning(err)
        return None, "Unavailable"
    labels = [f"{d['index']}: {d['name']} ({d['channels']}ch)" for d in devices]
    choice = st.selectbox("Microphone Input Device", labels, key=f"{key_prefix}_mic_select")
    idx = labels.index(choice)
    dev = devices[idx]
    st.session_state.selected_in_idx = dev["index"]
    st.session_state.selected_in_name = dev["name"]
    return dev["index"], dev["name"]


def _select_output_device(bridge: TransducerBridge, key_prefix: str = "out"):
    devices, err = bridge.list_output_devices()
    if err:
        st.warning(err)
        return None, "Unavailable"
    labels = [f"{d['index']}: {d['name']} ({d['channels']}ch)" for d in devices]
    choice = st.selectbox("Audio Output Device (Speaker / Headphones)", labels, key=f"{key_prefix}_out_select")
    idx = labels.index(choice)
    dev = devices[idx]
    st.session_state.selected_out_idx = dev["index"]
    st.session_state.selected_out_name = dev["name"]
    return dev["index"], dev["name"]


def _process_and_store(samples: np.ndarray, sr: int, normalize: bool, source_label: str) -> ProcessingResult:
    processor: AudioProcessor = st.session_state.processor
    store: CartesianDataStore = st.session_state.store
    logger: SystemLogger = st.session_state.logger

    res = processor.process(samples, sr, normalize=normalize)
    st.session_state.last_processing = res
    st.session_state.processing_status = res.status

    if res.status == "ERROR":
        logger.error("PROCESSING", f"{source_label} processing failed: {res.error}")
    else:
        store.add_record(
            sample_rate=res.sample_rate,
            duration=res.duration_s,
            sample_count=res.sample_count,
            rms_amplitude=res.rms_amplitude,
            peak_amplitude=res.peak_amplitude,
            dominant_frequency=res.dominant_frequency_hz,
            processing_status=res.status,
        )
        logger.info(
            "PROCESSING",
            f"Processing completed for {source_label} (dom={res.dominant_frequency_hz:.1f} Hz, rms={res.rms_amplitude:.4f}).",
        )
    return res


def render_dashboard() -> None:
    rec: Optional[RecordingResult] = st.session_state.last_recording
    proc: Optional[ProcessingResult] = st.session_state.last_processing
    gen: Optional[GeneratedSignal] = st.session_state.last_generated
    fb: Optional[FeedbackResult] = st.session_state.last_feedback_res

    st.markdown(
        '<div class="status-banner">'
        'Software-only audio processing &amp; acoustic feedback POC. '
        'No physical orb generation or unverified energy structure is claimed.'
        '</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.markdown(_metric_card("Microphone Status", st.session_state.mic_status, st.session_state.selected_in_name[:26]), unsafe_allow_html=True)
    c2.markdown(_metric_card("Audio Input Level", f"{rec.rms:.4f}" if rec else "0.0000", f"Peak: {rec.peak:.4f}" if rec else "No recording yet"), unsafe_allow_html=True)
    c3.markdown(_metric_card("Selected Frequency", f"{gen.frequency_hz:.1f} Hz" if gen else "—", gen.waveform if gen else "Generate signal"), unsafe_allow_html=True)
    c4.markdown(_metric_card("Generated Duration", f"{gen.duration_s:.2f} s" if gen else "—", f"{gen.sample_rate} Hz" if gen else "Default: 2.00 s"), unsafe_allow_html=True)
    c5.markdown(_metric_card("Processing Status", st.session_state.processing_status, f"Dom: {proc.dominant_frequency_hz:.1f} Hz" if proc and proc.status != "ERROR" else "Awaiting audio"), unsafe_allow_html=True)
    c6.markdown(_metric_card("Feedback Status", st.session_state.feedback_status, f"Diff: {fb.freq_difference_hz:.1f} Hz" if fb and fb.status != "ERROR" else "Run Feedback Analysis"), unsafe_allow_html=True)

    st.write("")
    left, right = st.columns(2)
    with left:
        if rec is not None and rec.samples.size > 0:
            st.plotly_chart(plot_waveform(rec.samples, rec.sample_rate, "Latest Microphone Waveform", "#38bdf8"), use_container_width=True)
        else:
            st.info("Capture audio in **Microphone Input** to view live waveform data.")
    with right:
        if gen is not None:
            st.plotly_chart(plot_waveform(gen.samples, gen.sample_rate, f"Generated {gen.waveform} ({gen.frequency_hz:.0f} Hz) — first 50 ms", "#60a5fa", max_s=0.05), use_container_width=True)
        else:
            st.info("Create a test tone in **Signal Generator** to preview its waveform.")

    st.subheader("Workflow Summary")
    steps = pd.DataFrame([
        {"Step": "1. Microphone Capture", "Status": st.session_state.mic_status, "Detail": f"{rec.sample_count:,} samples @ {rec.sample_rate} Hz" if rec else "Pending"},
        {"Step": "2. Signal Processing (FFT)", "Status": st.session_state.processing_status, "Detail": f"Dominant: {proc.dominant_frequency_hz:.1f} Hz" if proc and proc.status != "ERROR" else "Pending"},
        {"Step": "3. Signal Generation", "Status": "READY" if gen else "IDLE", "Detail": f"{gen.waveform} | {gen.frequency_hz:.1f} Hz | amp {gen.amplitude:.2f}" if gen else "Pending"},
        {"Step": "4. Feedback Analysis", "Status": st.session_state.feedback_status, "Detail": f"Similarity: {fb.spectral_similarity * 100:.1f}%" if fb and fb.status != "ERROR" else "Pending"},
    ])
    st.dataframe(steps, hide_index=True, use_container_width=True)


@st.fragment(run_every="0.35s")
def _render_live_stream_monitor(
    mic: MicrophoneManager,
    camera: CameraManager,
    show_camera: bool,
) -> None:
    snap = mic.get_live_snapshot(window_s=2.0)
    elapsed = snap["elapsed_s"]
    mins, secs = divmod(elapsed, 60.0)
    level_pct = min(100.0, max(0.0, snap["peak"] * 180.0))

    st.markdown(
        f'<div class="live-badge"><span class="live-dot"></span>'
        f'LIVE RECORDING &nbsp;•&nbsp; {int(mins):02d}:{secs:04.1f} &nbsp;•&nbsp; '
        f'{snap["sample_rate"]} Hz &nbsp;•&nbsp; {snap["device_name"]}'
        f'{" &nbsp;•&nbsp; CAM LIVE" if (show_camera and camera.is_active) else ""}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="level-bar-bg"><div class="level-bar-fill" style="width:{level_pct:.1f}%;"></div></div>',
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Elapsed", f"{elapsed:.1f} s")
    m2.metric("Captured Samples", f"{snap['total_samples']:,}")
    m3.metric("Live RMS", f"{snap['rms']:.5f}")
    m4.metric("Live Peak", f"{snap['peak']:.5f}")

    if show_camera:
        c_wave, c_cam = st.columns([1.35, 1.0])
    else:
        c_wave, c_cam = st.container(), None

    with c_wave:
        if snap["samples"].size > 0:
            fig = plot_waveform(
                snap["samples"],
                snap["sample_rate"],
                "Live Microphone Waveform (Latest 2.0 s)",
                color="#ef4444",
            )
            fig.update_yaxes(range=[-0.5, 0.5])
            st.plotly_chart(fig, use_container_width=True, key="live_mic_waveform")
        else:
            st.info("Waiting for first audio frames from microphone...")

    if c_cam is not None:
        with c_cam:
            frame_rgb, fps, brightness, motion, err = camera.read_frame()
            if err:
                st.warning(f"Camera: {err}")
            elif frame_rgb is not None:
                b64 = camera.frame_to_b64_jpeg(frame_rgb, quality=75)
                if b64:
                    st.markdown(
                        f'<img src="data:image/jpeg;base64,{b64}" '
                        f'style="width:100%;height:260px;object-fit:contain;background:#060b18;'
                        f'border-radius:10px;border:1px solid #1e3a5f;" />',
                        unsafe_allow_html=True,
                    )
                st.caption(
                    f"**Live Camera** • FPS: `{fps:.1f}` • Brightness: `{brightness:.2f}` • Motion: `{motion:.3f}`"
                )


def render_microphone() -> None:
    st.header("Microphone Input & Camera Capture")
    mic: MicrophoneManager = st.session_state.mic
    camera: CameraManager = st.session_state.camera
    logger: SystemLogger = st.session_state.logger

    tab_browser, tab_webrtc, tab_local = st.tabs([
        "🌐 Browser Capture (Cloud-Ready)",
        "📡 Live WebRTC Stream",
        "💻 Local Hardware (SoundDevice / OpenCV)",
    ])

    with tab_browser:
        st.caption(
            "Works on **Streamlit Cloud and local browsers**. Your browser asks directly for "
            "microphone & camera permission — no server-side PortAudio devices required."
        )
        # Browser Capture Settings (matching Local Hardware options)
        opt1, opt2, opt3 = st.columns([1.1, 1.0, 1.0])
        with opt1:
            b_target_sr = st.selectbox(
                "Target Sample Rate (Hz)",
                SUPPORTED_SAMPLE_RATES,
                index=SUPPORTED_SAMPLE_RATES.index(DEFAULT_SAMPLE_RATE),
                key="browser_sr",
            )
        with opt2:
            b_normalize = st.checkbox("Auto-Normalize Audio", value=True, key="browser_norm")
        with opt3:
            b_show_cam = st.checkbox("Show Browser Camera", value=True, key="browser_show_cam")

        st.divider()
        if b_show_cam:
            bc1, bc2 = st.columns(2)
        else:
            bc1, bc2 = st.container(), None

        with bc1:
            st.markdown("**Browser Microphone (`st.audio_input`)**")
            audio_file = st.audio_input("Record from your browser microphone", key="pi_browser_audio")
            if audio_file is not None:
                raw_bytes = audio_file.getvalue()
                ba1, ba2 = st.columns(2)
                with ba1:
                    if st.button("Analyze Browser Recording", type="primary", use_container_width=True):
                        try:
                            samples, sr_b = parse_wav_bytes(raw_bytes)
                            # Resample if browser mic rate differs from target rate
                            if samples.size > 0 and int(sr_b) != int(b_target_sr):
                                new_len = max(1, int(round(samples.size * (float(b_target_sr) / float(sr_b)))))
                                x_old = np.linspace(0.0, 1.0, samples.size)
                                x_new = np.linspace(0.0, 1.0, new_len)
                                samples = np.interp(x_new, x_old, samples).astype(np.float32)
                                sr_b = int(b_target_sr)
                            rms_b = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) if samples.size else 0.0
                            peak_b = float(np.max(np.abs(samples))) if samples.size else 0.0
                            res = RecordingResult(
                                samples=samples,
                                sample_rate=sr_b,
                                duration_s=(samples.size / float(sr_b)) if sr_b > 0 else 0.0,
                                sample_count=int(samples.size),
                                rms=rms_b,
                                peak=peak_b,
                                device_name="Browser Microphone",
                                captured_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                status="OK",
                            )
                            st.session_state.last_recording = res
                            st.session_state.mic_status = "CAPTURED"
                            logger.info("MICROPHONE", f"Browser audio captured ({res.sample_count} samples @ {res.sample_rate} Hz, RMS={res.rms:.4f}).")
                            _process_and_store(res.samples, res.sample_rate, normalize=b_normalize, source_label="Browser Microphone")
                            st.success(f"Captured {res.duration_s:.2f} s ({res.sample_count:,} samples @ {res.sample_rate} Hz) — sent to Signal Processing & Cartesian Data.")
                        except Exception as exc:
                            st.session_state.mic_status = "ERROR"
                            logger.error("MICROPHONE", f"Browser audio decode failed: {exc}")
                            st.error(f"Could not decode browser audio: {exc}")
                with ba2:
                    st.download_button(
                        "Download Browser WAV",
                        data=raw_bytes,
                        file_name="browser_mic_recording.wav",
                        mime="audio/wav",
                        use_container_width=True,
                    )

        if bc2 is not None:
            with bc2:
                st.markdown("**Browser Camera (`st.camera_input`)**")
                cam_file = st.camera_input("Capture from your browser camera", key="pi_browser_cam")
                if cam_file is not None:
                    rgb, brightness = decode_camera_bytes(cam_file.getvalue())
                    if rgb is not None:
                        st.caption(f"Camera Brightness: **`{brightness:.2f}`** • Resolution: `{rgb.shape[1]}×{rgb.shape[0]}`")
                        logger.info("CAMERA", f"Browser camera frame captured (brightness={brightness:.2f}).")

    with tab_webrtc:
        st.caption(
            "Continuous real-time **browser audio + video** streaming via WebRTC (`streamlit-webrtc`). "
            "Works directly in modern browsers on both local and cloud deployments."
        )
        if WEBRTC_AVAILABLE:
            start_browser_webrtc(key="pi-live-webrtc")
        else:
            st.info(
                "WebRTC streaming requires `streamlit-webrtc` and `av`. "
                "Install locally with `pip install streamlit-webrtc av` (or redeploy Streamlit Cloud — "
                "both are already added to `requirements.txt`)."
            )
            st.caption(f"Current status: `{WEBRTC_ERROR}`")

    with tab_local:
        col_cfg, col_ctrl = st.columns([1.2, 1])
        with col_cfg:
            dev_idx, dev_name = _select_input_device(mic, "mic")
            sr = st.selectbox("Sample Rate (Hz)", SUPPORTED_SAMPLE_RATES, index=SUPPORTED_SAMPLE_RATES.index(DEFAULT_SAMPLE_RATE))
            duration = st.slider("Recording Duration (s)", float(MIN_RECORD_DURATION), float(MAX_RECORD_DURATION), float(DEFAULT_RECORD_DURATION), 0.5)
            enable_cam = st.checkbox("Show Live Camera Video while streaming", value=True, disabled=not camera.is_available)
            cam_idx = st.number_input("Camera Index", min_value=0, max_value=5, value=0, step=1, disabled=not enable_cam or not camera.is_available)
            if not camera.is_available:
                st.caption(f"Camera unavailable: {camera.unavailable_reason}")

        with col_ctrl:
            st.markdown("**Capture Controls**")
            b1, b2, b3 = st.columns(3)
            with b1:
                if st.button("Record Clip", type="primary", use_container_width=True, disabled=dev_idx is None or mic.is_recording):
                    logger.info("MICROPHONE", f"Microphone started ({dev_name}, {duration:.1f}s @ {sr} Hz).")
                    st.session_state.mic_status = "RECORDING"
                    with st.spinner(f"Recording {duration:.1f} s from {dev_name}..."):
                        res = mic.record(duration_s=duration, sample_rate=sr, device_index=dev_idx, device_name=dev_name)
                    if res.status == "OK":
                        st.session_state.last_recording = res
                        st.session_state.mic_status = "CAPTURED"
                        logger.info("MICROPHONE", f"Audio captured ({res.sample_count} samples, RMS={res.rms:.4f}, peak={res.peak:.4f}).")
                        _process_and_store(res.samples, res.sample_rate, normalize=True, source_label="Microphone Clip")
                    else:
                        st.session_state.mic_status = "ERROR"
                        logger.error("MICROPHONE", res.error or "Unknown recording error.")
                        st.error(res.error)
                    st.rerun()
            with b2:
                if st.button("Start Stream", use_container_width=True, disabled=dev_idx is None or mic.is_recording):
                    ok, err = mic.start_stream(sample_rate=sr, device_index=dev_idx, device_name=dev_name)
                    if ok:
                        if enable_cam and camera.is_available:
                            cam_ok, cam_err = camera.start(int(cam_idx))
                            if cam_ok:
                                logger.info("CAMERA", f"Live camera started (Camera {int(cam_idx)}).")
                            else:
                                logger.warning("CAMERA", cam_err or "Failed to open camera.")
                        st.session_state.mic_status = "STREAMING"
                        logger.info("MICROPHONE", f"Live stream started on {dev_name} ({sr} Hz).")
                        st.rerun()
                    else:
                        st.session_state.mic_status = "ERROR"
                        logger.error("MICROPHONE", err or "Failed to start stream.")
                        st.error(err)
            with b3:
                if st.button("Stop Stream", use_container_width=True, disabled=not mic.is_recording):
                    camera.stop()
                    res = mic.stop_stream()
                    if res.status == "OK":
                        st.session_state.last_recording = res
                        st.session_state.mic_status = "CAPTURED"
                        logger.info("MICROPHONE", f"Stream stopped — audio captured ({res.duration_s:.2f}s, {res.sample_count} samples).")
                        _process_and_store(res.samples, res.sample_rate, normalize=True, source_label="Microphone Stream")
                    else:
                        st.session_state.mic_status = "ERROR"
                        logger.error("MICROPHONE", res.error or "No audio captured.")
                        st.error(res.error)
                    st.rerun()

            if mic.is_recording:
                if enable_cam and not camera.is_active and camera.is_available:
                    camera.start(int(cam_idx))
                elif not enable_cam and camera.is_active:
                    camera.stop()
                st.error("● LIVE — Microphone stream is actively recording. Click **Stop Stream** when done.")

        if mic.is_recording:
            st.divider()
            _render_live_stream_monitor(mic, camera, show_camera=bool(enable_cam and camera.is_available))

    rec: Optional[RecordingResult] = st.session_state.last_recording
    if rec is not None and rec.samples.size > 0:
        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Duration", f"{rec.duration_s:.2f} s")
        m2.metric("Sample Count", f"{rec.sample_count:,}")
        m3.metric("RMS Level", f"{rec.rms:.5f}")
        m4.metric("Peak Amplitude", f"{rec.peak:.5f}")

        st.plotly_chart(plot_waveform(rec.samples, rec.sample_rate, f"Recorded Waveform — {rec.device_name} ({rec.captured_at})"), use_container_width=True)

        wav_bytes = samples_to_wav_bytes(rec.samples, rec.sample_rate)
        d1, d2 = st.columns([1, 1])
        with d1:
            st.download_button("Download Recording (WAV)", data=wav_bytes, file_name="mic_recording.wav", mime="audio/wav", use_container_width=True)
        with d2:
            if st.button("Save WAV to data/recordings/", use_container_width=True):
                saved = mic.save_recording(rec.samples, rec.sample_rate)
                logger.info("MICROPHONE", f"Saved recording to {saved.name}.")
                st.success(f"Saved: `{saved}`")
        st.audio(wav_bytes, format="audio/wav")


def render_processing() -> None:
    st.header("Signal Processing Engine")
    st.caption("Independent FFT and amplitude analysis module (decoupled from any database schema).")

    source_choice = st.radio(
        "Audio Source",
        ["Latest Microphone Recording", "Latest Feedback Recording", "Latest Generated Signal"],
        horizontal=True,
    )
    normalize = st.checkbox("Safely normalize audio before display", value=True)
    max_freq_plot = st.slider("Spectrum Max Frequency (Hz)", 500, 10000, 2000, 100)

    samples, sr = None, DEFAULT_SAMPLE_RATE
    if source_choice == "Latest Microphone Recording" and st.session_state.last_recording:
        samples = st.session_state.last_recording.samples
        sr = st.session_state.last_recording.sample_rate
    elif source_choice == "Latest Feedback Recording" and st.session_state.last_feedback_rec:
        samples = st.session_state.last_feedback_rec.samples
        sr = st.session_state.last_feedback_rec.sample_rate
    elif source_choice == "Latest Generated Signal" and st.session_state.last_generated:
        samples = st.session_state.last_generated.samples
        sr = st.session_state.last_generated.sample_rate

    if st.button("Run Signal Processing (FFT)", type="primary"):
        if samples is None or samples.size == 0:
            st.warning(f"No audio available for '{source_choice}'.")
        else:
            res = _process_and_store(samples, sr, normalize=normalize, source_label=source_choice)
            if res.status == "ERROR":
                st.error(res.error)
            elif res.status == "WARNING":
                st.warning(res.error)
            else:
                st.success("Signal processing completed and record saved to Cartesian Data.")

    proc: Optional[ProcessingResult] = st.session_state.last_processing
    if proc is not None and proc.status != "ERROR":
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Processing Status", proc.status)
        p2.metric("RMS Amplitude", f"{proc.rms_amplitude:.5f}")
        p3.metric("Peak Amplitude", f"{proc.peak_amplitude:.5f}")
        p4.metric("Dominant Frequency", f"{proc.dominant_frequency_hz:.2f} Hz")

        st.plotly_chart(plot_spectrum(proc.freqs_hz, proc.magnitudes, "FFT Frequency Spectrum", max_freq=float(max_freq_plot)), use_container_width=True)
        st.plotly_chart(plot_waveform(proc.normalized_samples, proc.sample_rate, "Normalized Signal Waveform", "#34d399"), use_container_width=True)
    else:
        st.info("Select an audio source and click **Run Signal Processing (FFT)**.")


def render_cartesian_data() -> None:
    st.header("Cartesian Data Store")
    st.caption("Structured metadata table backed by Pandas + CSV/JSON. Storage layer is replaceable for a future Cartesian database.")

    store: CartesianDataStore = st.session_state.store
    df = store.get_dataframe()

    c1, c2, c3 = st.columns([1, 1, 1])
    with c1:
        st.download_button("Export CSV", data=store.export_csv(), file_name="cartesian_records.csv", mime="text/csv", use_container_width=True)
    with c2:
        st.download_button("Export JSON", data=store.export_json(), file_name="cartesian_records.json", mime="application/json", use_container_width=True)
    with c3:
        if st.button("Clear Stored Records", use_container_width=True):
            store.clear()
            st.session_state.logger.info("DATA", "Cartesian data store cleared.")
            st.rerun()

    st.metric("Total Stored Records", len(df))
    st.dataframe(df, hide_index=True, use_container_width=True)


def render_signal_generator() -> None:
    st.header("Signal Generator")
    gen_engine: SignalGenerator = st.session_state.generator
    bridge: TransducerBridge = st.session_state.bridge
    logger: SystemLogger = st.session_state.logger

    c_left, c_right = st.columns([1, 1.3])
    with c_left:
        waveform = st.selectbox("Waveform Type", SUPPORTED_WAVEFORMS, index=SUPPORTED_WAVEFORMS.index(DEFAULT_WAVEFORM))
        freq = st.number_input("Frequency (Hz)", float(MIN_FREQUENCY_HZ), float(MAX_FREQUENCY_HZ), float(DEFAULT_FREQUENCY_HZ), 10.0)
        amp = st.slider("Amplitude (Safe Limit ≤ 0.85)", float(MIN_AMPLITUDE), float(MAX_SAFE_AMPLITUDE), float(DEFAULT_AMPLITUDE), 0.01)
        dur = st.slider("Duration (s)", float(MIN_GEN_DURATION), float(MAX_GEN_DURATION), float(DEFAULT_GEN_DURATION), 0.1)
        sr = st.selectbox("Sample Rate (Hz)", SUPPORTED_SAMPLE_RATES, index=SUPPORTED_SAMPLE_RATES.index(DEFAULT_SAMPLE_RATE), key="gen_sr")
        out_idx, out_name = _select_output_device(bridge, "gen")

        if st.button("Generate Signal", type="primary", use_container_width=True):
            try:
                sig = gen_engine.generate(waveform=waveform, frequency_hz=freq, amplitude=amp, duration_s=dur, sample_rate=sr)
                st.session_state.last_generated = sig
                logger.info("GENERATOR", f"Signal generated: {sig.waveform} {sig.frequency_hz:.1f} Hz, amp={sig.amplitude:.2f}, dur={sig.duration_s:.2f}s @ {sig.sample_rate} Hz.")
                st.success("Signal generated.")
            except ValueError as exc:
                logger.error("GENERATOR", str(exc))
                st.error(str(exc))

    with c_right:
        sig: Optional[GeneratedSignal] = st.session_state.last_generated
        if sig is not None:
            m1, m2, m3 = st.columns(3)
            m1.metric("Frequency", f"{sig.frequency_hz:.1f} Hz")
            m2.metric("RMS / Peak", f"{sig.rms:.3f} / {sig.peak:.3f}")
            m3.metric("Samples", f"{sig.samples.size:,}")

            b1, b2, b3 = st.columns(3)
            with b1:
                if st.button("Play Signal", use_container_width=True, disabled=out_idx is None):
                    report = bridge.play(sig.samples, sig.sample_rate, device_index=out_idx, device_name=out_name, blocking=False)
                    if report.status == "ERROR":
                        logger.error("TRANSDUCER", report.message)
                        st.error(report.message)
                    else:
                        logger.info("TRANSDUCER", report.message)
                        st.success(report.message)
            with b2:
                if st.button("Stop Playback", use_container_width=True):
                    report = bridge.stop()
                    logger.info("TRANSDUCER", report.message)
                    st.info(report.message)
            with b3:
                st.download_button("Download WAV", data=sig.wav_bytes, file_name=f"{sig.waveform.lower()}_{int(sig.frequency_hz)}hz.wav", mime="audio/wav", use_container_width=True)

            st.audio(sig.wav_bytes, format="audio/wav")
            st.plotly_chart(plot_waveform(sig.samples, sig.sample_rate, f"{sig.waveform} Waveform (first 50 ms)", "#60a5fa", max_s=0.05), use_container_width=True)
            proc = st.session_state.processor.process(sig.samples, sig.sample_rate, normalize=False)
            st.plotly_chart(plot_spectrum(proc.freqs_hz, proc.magnitudes, "Generated Signal FFT Spectrum", max_freq=max(1000.0, sig.frequency_hz * 5.0)), use_container_width=True)
        else:
            st.info("Configure parameters on the left and click **Generate Signal**.")


def render_transducer_bridge() -> None:
    st.header("Transducer Bridge")
    st.markdown(
        '<div class="safety-box">'
        '<strong>Safety Notice:</strong> This POC routes bounded audio waveforms only to your '
        'laptop speaker or headphones. <strong>Do NOT connect an external electromagnetic coil '
        'directly to a headphone jack.</strong> Any future external EM transducer requires a '
        'separately engineered, current-limited driver circuit and bench safety testing.'
        '</div>',
        unsafe_allow_html=True,
    )
    st.write("")

    bridge: TransducerBridge = st.session_state.bridge
    logger: SystemLogger = st.session_state.logger
    sig: Optional[GeneratedSignal] = st.session_state.last_generated

    out_idx, out_name = _select_output_device(bridge, "tb")

    if sig is None:
        st.info("No generated signal loaded yet. Create one in **Signal Generator** first.")
        return

    _, err = bridge.validate_waveform(sig.samples, sig.sample_rate)
    if err:
        st.error(f"Validation FAILED: {err}")
    else:
        st.success(f"Validation PASSED — peak {sig.peak:.3f} ≤ {MAX_SAFE_AMPLITUDE:.2f} safe limit.")

    b1, b2 = st.columns(2)
    with b1:
        if st.button("Send to Output Device (Play)", type="primary", use_container_width=True, disabled=out_idx is None or err is not None):
            report = bridge.play(sig.samples, sig.sample_rate, device_index=out_idx, device_name=out_name, blocking=False)
            if report.status == "ERROR":
                logger.error("TRANSDUCER", report.message)
                st.error(report.message)
            else:
                logger.info("TRANSDUCER", report.message)
                st.success(report.message)
    with b2:
        if st.button("Stop Output", use_container_width=True):
            report = bridge.stop()
            logger.info("TRANSDUCER", report.message)
            st.info(report.message)

    if bridge.last_report is not None:
        r = bridge.last_report
        st.subheader("Last Playback Report")
        st.json({
            "status": r.status,
            "device": r.device_name,
            "sample_rate_hz": r.sample_rate,
            "duration_s": round(r.duration_s, 3),
            "rms": round(r.rms, 5),
            "peak": round(r.peak, 5),
            "timestamp": r.timestamp,
            "message": r.message,
        })


def render_feedback_analysis() -> None:
    st.header("Feedback Analysis")
    st.caption(
        "Play the generated signal through your speaker, record it with your microphone, "
        "and compare the frequency and spectral similarity."
    )

    sig: Optional[GeneratedSignal] = st.session_state.last_generated
    mic: MicrophoneManager = st.session_state.mic
    bridge: TransducerBridge = st.session_state.bridge
    analyzer: FeedbackAnalyzer = st.session_state.analyzer
    logger: SystemLogger = st.session_state.logger

    if sig is None:
        st.warning("Generate a signal in **Signal Generator** first (default: 200 Hz Sine, 2 s).")
        return

    c1, c2 = st.columns(2)
    with c1:
        in_idx, in_name = _select_input_device(mic, "fb")
    with c2:
        out_idx, out_name = _select_output_device(bridge, "fb")

    st.write(f"Active test signal: **{sig.waveform} | {sig.frequency_hz:.1f} Hz | amp {sig.amplitude:.2f} | {sig.duration_s:.2f} s @ {sig.sample_rate} Hz**")

    b1, b2 = st.columns(2)
    with b1:
        if st.button("Play & Record Feedback (Simultaneous)", type="primary", use_container_width=True, disabled=in_idx is None or out_idx is None):
            try:
                import sounddevice as sd
                logger.info("FEEDBACK", f"Simultaneous playback/capture started ({out_name} -> {in_name}).")
                with st.spinner("Playing through speaker and recording microphone feedback..."):
                    recorded = sd.playrec(
                        sig.samples,
                        samplerate=sig.sample_rate,
                        channels=1,
                        dtype="float32",
                        device=(in_idx, out_idx),
                        blocking=True,
                    )
                fb_rec = RecordingResult(
                    samples=recorded[:, 0].copy(),
                    sample_rate=sig.sample_rate,
                    duration_s=recorded.shape[0] / float(sig.sample_rate),
                    sample_count=int(recorded.shape[0]),
                    rms=float(np.sqrt(np.mean(recorded.astype(np.float64) ** 2))),
                    peak=float(np.max(np.abs(recorded))),
                    device_name=in_name,
                    captured_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    status="OK",
                )
                st.session_state.last_feedback_rec = fb_rec
                fb_res = analyzer.analyze(sig.samples, sig.frequency_hz, sig.amplitude, fb_rec.samples, sig.sample_rate)
                st.session_state.last_feedback_res = fb_res
                st.session_state.feedback_status = fb_res.status
                logger.info("FEEDBACK", f"Feedback captured & analyzed: detected={fb_res.detected_freq_hz:.1f} Hz, diff={fb_res.freq_difference_hz:.1f} Hz, sim={fb_res.spectral_similarity:.3f}.")
                st.rerun()
            except Exception as exc:
                st.session_state.feedback_status = "ERROR"
                logger.error("FEEDBACK", f"Simultaneous feedback failed: {exc}")
                st.error(f"Simultaneous playback/capture failed: {exc}")

    with b2:
        if st.button("Use Latest Microphone Recording", use_container_width=True, disabled=st.session_state.last_recording is None):
            rec = st.session_state.last_recording
            st.session_state.last_feedback_rec = rec
            fb_res = analyzer.analyze(sig.samples, sig.frequency_hz, sig.amplitude, rec.samples, rec.sample_rate)
            st.session_state.last_feedback_res = fb_res
            st.session_state.feedback_status = fb_res.status
            logger.info("FEEDBACK", f"Analyzed latest mic clip as feedback: detected={fb_res.detected_freq_hz:.1f} Hz, diff={fb_res.freq_difference_hz:.1f} Hz.")
            st.rerun()

    fb: Optional[FeedbackResult] = st.session_state.last_feedback_res
    if fb is not None:
        st.divider()
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Generated Freq", f"{fb.generated_freq_hz:.1f} Hz")
        m2.metric("Detected Freq", f"{fb.detected_freq_hz:.1f} Hz")
        m3.metric("Generated Amp", f"{fb.generated_amplitude:.2f}")
        m4.metric("Feedback RMS", f"{fb.feedback_rms:.4f}")
        m5.metric("Freq Difference", f"{fb.freq_difference_hz:.1f} Hz")
        m6.metric("Spectral Similarity", f"{fb.spectral_similarity * 100:.1f}%")

        if fb.status == "OK":
            st.success(fb.note)
        elif fb.status == "WEAK_SIGNAL":
            st.warning(fb.note)
        else:
            st.error(fb.error or fb.note)

        if fb.gen_proc and fb.fb_proc:
            fig_cmp = go.Figure()
            f_max = min(sig.sample_rate / 2.0, max(1500.0, sig.frequency_hz * 5.0))
            g_mask = fb.gen_proc.freqs_hz <= f_max
            f_mask = fb.fb_proc.freqs_hz <= f_max
            g_norm = fb.gen_proc.magnitudes[g_mask]
            f_norm = fb.fb_proc.magnitudes[f_mask]
            if g_norm.size and np.max(g_norm) > 0:
                g_norm = g_norm / np.max(g_norm)
            if f_norm.size and np.max(f_norm) > 0:
                f_norm = f_norm / np.max(f_norm)
            fig_cmp.add_trace(go.Scatter(x=fb.gen_proc.freqs_hz[g_mask], y=g_norm, mode="lines", name="Generated (norm)", line=dict(color="#38bdf8", width=1.8)))
            fig_cmp.add_trace(go.Scatter(x=fb.fb_proc.freqs_hz[f_mask], y=f_norm, mode="lines", name="Feedback (norm)", line=dict(color="#f97316", width=1.5)))
            fig_cmp.update_layout(
                title="Normalized Spectrum Comparison (Generated vs. Captured Feedback)",
                template="plotly_dark",
                paper_bgcolor="#0f172a",
                plot_bgcolor="#0b1220",
                xaxis_title="Frequency (Hz)",
                yaxis_title="Normalized Magnitude",
                height=320,
            )
            st.plotly_chart(fig_cmp, use_container_width=True)

        st.info(
            "**Acoustic Limitations:** Room acoustics, speaker frequency roll-off (especially below ~150 Hz on laptop speakers), "
            "microphone placement, and background noise all affect feedback measurements. Exact waveform matching should not "
            "be expected in open-air recordings."
        )


def render_logs() -> None:
    st.header("System Logs")
    logger: SystemLogger = st.session_state.logger

    c1, c2, c3, c4 = st.columns([1, 1, 1, 1])
    with c1:
        lvl = st.selectbox("Level", ["ALL", "INFO", "WARNING", "ERROR"])
    with c2:
        cats = ["ALL"] + logger.categories()
        cat = st.selectbox("Category", cats)
    with c3:
        st.download_button("Export Logs (JSON)", data=logger.export_json(), file_name="system_logs.json", mime="application/json", use_container_width=True)
    with c4:
        if st.button("Clear Logs", use_container_width=True):
            logger.clear()
            st.rerun()

    entries = logger.get_entries(level_filter=lvl, category_filter=cat)
    if entries:
        df = pd.DataFrame(entries)[["timestamp", "level", "category", "message"]]
        st.dataframe(df, hide_index=True, use_container_width=True)
    else:
        st.info("No log entries match the current filter.")


def _status_pill_class(status: str) -> str:
    s = (status or "").upper()
    if s in ("OK", "CAPTURED", "READY", "COMPLETED"):
        return "ok"
    if s in ("STREAMING", "RECORDING", "ERROR", "PLAYING"):
        return "live"
    if s in ("NOT RUN", "WARNING", "WEAK_SIGNAL"):
        return "warn"
    return "idle"


def main() -> None:
    init_session()
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    nav_items = [
        ("Dashboard", "📊  Dashboard"),
        ("Microphone Input", "🎙️  Microphone Input"),
        ("Signal Processing", "📈  Signal Processing"),
        ("Cartesian Data", "🗄️  Cartesian Data"),
        ("Signal Generator", "〰️  Signal Generator"),
        ("Transducer Bridge", "🔊  Transducer Bridge"),
        ("Feedback Analysis", "🔁  Feedback Analysis"),
        ("System Logs", "📋  System Logs"),
    ]
    label_to_key = {lbl: key for key, lbl in nav_items}

    with st.sidebar:
        st.markdown(
            '<div class="nav-brand">'
            '<div class="nav-logo">∞</div>'
            '<div><div class="nav-title">PROJECT INFINITY</div>'
            '<div class="nav-sub">Signal Processing Engine</div></div>'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="nav-section-lbl">Navigation</div>', unsafe_allow_html=True)
        selected_label = st.radio(
            "Navigation",
            [lbl for _, lbl in nav_items],
            label_visibility="collapsed",
        )
        section = label_to_key[selected_label]

        mic_s = st.session_state.mic_status
        proc_s = st.session_state.processing_status
        fb_s = st.session_state.feedback_status
        st.markdown(
            '<div class="sys-status-card">'
            '<div class="nav-section-lbl" style="margin-top:0;">System Status</div>'
            f'<div class="sys-row"><span>Microphone</span><span class="sys-pill {_status_pill_class(mic_s)}">{mic_s}</span></div>'
            f'<div class="sys-row"><span>Processing</span><span class="sys-pill {_status_pill_class(proc_s)}">{proc_s}</span></div>'
            f'<div class="sys-row"><span>Feedback</span><span class="sys-pill {_status_pill_class(fb_s)}">{fb_s}</span></div>'
            '</div>'
            '<div class="nav-footer">CAPTURE • ANALYZE • VALIDATE</div>',
            unsafe_allow_html=True,
        )

    st.title(APP_TITLE)
    st.caption(APP_SUBTITLE)

    if section == "Dashboard":
        render_dashboard()
    elif section == "Microphone Input":
        render_microphone()
    elif section == "Signal Processing":
        render_processing()
    elif section == "Cartesian Data":
        render_cartesian_data()
    elif section == "Signal Generator":
        render_signal_generator()
    elif section == "Transducer Bridge":
        render_transducer_bridge()
    elif section == "Feedback Analysis":
        render_feedback_analysis()
    elif section == "System Logs":
        render_logs()


if __name__ == "__main__":
    main()
