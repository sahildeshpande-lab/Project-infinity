"""Central configuration for Project Infinity – Signal Processing Engine POC."""
from pathlib import Path

APP_TITLE = "PROJECT INFINITY – SIGNAL PROCESSING ENGINE"
APP_SUBTITLE = "Software-Only Audio Processing, Generation & Acoustic Feedback POC"

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RECORDINGS_DIR = DATA_DIR / "recordings"
GENERATED_DIR = DATA_DIR / "generated_signals"
PROCESSED_DIR = DATA_DIR / "processed_data"
LOG_FILE = PROCESSED_DIR / "system_logs.json"
CARTESIAN_CSV = PROCESSED_DIR / "cartesian_records.csv"
CARTESIAN_JSON = PROCESSED_DIR / "cartesian_records.json"

for _d in (RECORDINGS_DIR, GENERATED_DIR, PROCESSED_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Audio defaults & safety limits
DEFAULT_SAMPLE_RATE = 44100
SUPPORTED_SAMPLE_RATES = [16000, 22050, 44100, 48000]
DEFAULT_RECORD_DURATION = 2.0
MIN_RECORD_DURATION = 0.5
MAX_RECORD_DURATION = 30.0

# Signal generator defaults & bounds
DEFAULT_WAVEFORM = "Sine"
SUPPORTED_WAVEFORMS = ["Sine", "Square", "Triangle"]
DEFAULT_FREQUENCY_HZ = 200.0
MIN_FREQUENCY_HZ = 20.0
MAX_FREQUENCY_HZ = 20000.0
DEFAULT_AMPLITUDE = 0.5
MIN_AMPLITUDE = 0.01
MAX_SAFE_AMPLITUDE = 0.85
DEFAULT_GEN_DURATION = 2.0
MIN_GEN_DURATION = 0.2
MAX_GEN_DURATION = 10.0

# Fade-in / fade-out edge smoothing (seconds) to avoid speaker clicks
FADE_DURATION_S = 0.015
