# Project Infinity – Signal Processing Engine (Python + Streamlit POC)

Software-only Proof of Concept demonstrating microphone audio capture, FFT signal processing,
configurable waveform generation, safe speaker playback, and acoustic feedback comparison.

> **Scope & Safety Notice:** This project is strictly a software POC. It does **not** claim to
> create a physical orb or generate any energy structure. Output audio is sent only to laptop
> speakers or headphones. **Do not connect an external EM coil directly to a headphone jack.**

## Folder Structure

```text
project-infinity/
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── modules/
│   ├── microphone.py
│   ├── audio_processor.py
│   ├── cartesian_data.py
│   ├── signal_generator.py
│   ├── transducer_bridge.py
│   ├── feedback_analyzer.py
│   └── logger.py
├── utils/
│   └── audio_utils.py
└── data/
    ├── recordings/
    ├── generated_signals/
    └── processed_data/
```

## Setup & Run

```powershell
cd c:\Users\Solace\Documents\project-infinity
pip install -r requirements.txt
streamlit run app.py
```

## Suggested Test Walkthrough

1. Open **Microphone Input**, select your laptop microphone, and click **Record Clip** (or **Start Stream** / **Stop Stream**).
2. View the waveform, RMS, peak amplitude, and dominant frequency in **Signal Processing**.
3. Check the stored metadata rows in **Cartesian Data** (exportable as CSV/JSON).
4. Open **Signal Generator**, generate the default **200 Hz Sine wave (2 s)**, play it, or download the WAV.
5. Open **Transducer Bridge** to verify waveform safety validation and playback status.
6. Open **Feedback Analysis**, click **Play & Record Feedback (Simultaneous)**, and inspect frequency difference and spectral similarity.
7. Check **System Logs** for timestamped records of every event and error.
