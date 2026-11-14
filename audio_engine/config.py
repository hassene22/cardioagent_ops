"""Central, environment-driven configuration of the audio-engine service."""
from __future__ import annotations

import os
from pathlib import Path


def _f(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _i(name: str, default: int) -> int:
    return int(os.getenv(name, default))


# --- Signal processing -------------------------------------------------------
TARGET_SR = _i("TARGET_SR", 2000)                  # resampling frequency (Hz)
SEGMENT_SECONDS = _f("SEGMENT_SECONDS", 5)         # fixed window: 2 s or 5 s
SEGMENT_SAMPLES = int(TARGET_SR * SEGMENT_SECONDS)
SEGMENT_OVERLAP = _f("SEGMENT_OVERLAP", 0.0)       # 0.0 -> no overlap
MAX_SEGMENTS = _i("MAX_SEGMENTS", 12)              # cap per request at inference
BANDPASS_LOW_HZ = 25.0
BANDPASS_HIGH_HZ = 400.0

# --- Mel-spectrogram / MFCC --------------------------------------------------
N_FFT = 512
HOP_LENGTH = 50
N_MELS = 64
N_MFCC = 20
FMIN = 20.0
MEL_FRAMES = 1 + SEGMENT_SAMPLES // HOP_LENGTH     # librosa center=True

# --- Paths -------------------------------------------------------------------
_DEFAULT_DATA = Path("/data") if Path("/data").exists() else Path(__file__).resolve().parent.parent / "data"
_DEFAULT_MODELS = Path("/models") if Path("/models").exists() else Path(__file__).resolve().parent / "models"

DATA_DIR = Path(os.getenv("DATA_DIR", str(_DEFAULT_DATA)))     # expects <DATA_DIR>/train/{normal,abnormal}
MODELS_DIR = Path(os.getenv("MODELS_DIR", str(_DEFAULT_MODELS)))
MODEL_FILE = MODELS_DIR / "cardio_model.onnx"
META_FILE = MODELS_DIR / "cardio_model.json"

# --- MLflow ------------------------------------------------------------------
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow-server:5000")
MLFLOW_EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "cardio-audio-benchmark")
REGISTERED_MODEL = os.getenv("REGISTERED_MODEL", "cardio_model")

SEED = _i("SEED", 42)
CLASS_NAMES = ["normal", "abnormal"]               # label 0 / label 1 (pathological)
