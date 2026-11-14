"""Signal pre-processing and feature extraction (resampling, normalisation, Mel, MFCC...)."""
from __future__ import annotations

import io
from typing import Union

import librosa
import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

from . import config as C

AudioSource = Union[str, bytes, bytearray, io.BytesIO]


def load_audio(source: AudioSource, sr: int = C.TARGET_SR) -> np.ndarray:
    """Load any wav source, convert to mono and resample to `sr` (default 2000 Hz)."""
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(bytes(source))
    y, _ = librosa.load(source, sr=sr, mono=True)
    return y.astype(np.float32)


def bandpass(y: np.ndarray, sr: int = C.TARGET_SR,
             low: float = C.BANDPASS_LOW_HZ, high: float = C.BANDPASS_HIGH_HZ,
             order: int = 4) -> np.ndarray:
    """Butterworth band-pass keeping the heart-sound band (25-400 Hz)."""
    if len(y) < 64:
        return y
    nyq = sr / 2.0
    high = min(high, nyq * 0.95)
    sos = butter(order, [low / nyq, high / nyq], btype="band", output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def normalize(y: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Remove DC offset and peak-normalise to [-1, 1]."""
    y = y - np.mean(y)
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    return (y / (peak + eps)).astype(np.float32)


def preprocess(y: np.ndarray, sr: int = C.TARGET_SR) -> np.ndarray:
    return normalize(bandpass(y, sr))


def _pad(y: np.ndarray, size: int) -> np.ndarray:
    if len(y) >= size:
        return y[:size]
    return np.pad(y, (0, size - len(y)), mode="wrap")  # repeat the beat pattern


def segment_signal(y: np.ndarray, seg_samples: int = C.SEGMENT_SAMPLES,
                   overlap: float = C.SEGMENT_OVERLAP,
                   max_segments: int | None = None) -> np.ndarray:
    """Cut a signal into fixed-length windows -> array (n_segments, seg_samples)."""
    n = len(y)
    if n == 0:
        raise ValueError("empty audio signal")
    if n <= seg_samples:
        return np.stack([_pad(y, seg_samples)])
    step = max(1, int(seg_samples * (1.0 - overlap)))
    segs, last_end = [], 0
    for start in range(0, n - seg_samples + 1, step):
        segs.append(y[start:start + seg_samples])
        last_end = start + seg_samples
    if n - last_end >= seg_samples // 2:               # keep a long-enough tail
        segs.append(_pad(y[last_end:], seg_samples))
    if max_segments:
        segs = segs[:max_segments]
    return np.stack(segs).astype(np.float32)


def mel_spectrogram(seg: np.ndarray, sr: int = C.TARGET_SR) -> np.ndarray:
    """Log-Mel spectrogram scaled to [0, 1] -> shape (N_MELS, frames)."""
    mel = librosa.feature.melspectrogram(
        y=seg, sr=sr, n_fft=C.N_FFT, hop_length=C.HOP_LENGTH,
        n_mels=C.N_MELS, fmin=C.FMIN, fmax=sr / 2.0, power=2.0)
    db = librosa.power_to_db(mel, ref=np.max, top_db=80.0)
    return ((db + 80.0) / 80.0).astype(np.float32)


def handcrafted_features(seg: np.ndarray, sr: int = C.TARGET_SR) -> np.ndarray:
    """1-D descriptor for classical ML: MFCC stats, delta, ZCR, centroid, rolloff, RMS (67 dims)."""
    kw = dict(n_fft=C.N_FFT, hop_length=C.HOP_LENGTH)
    mfcc = librosa.feature.mfcc(y=seg, sr=sr, n_mfcc=C.N_MFCC, n_mels=C.N_MELS, fmin=C.FMIN, **kw)
    delta = librosa.feature.delta(mfcc)
    zcr = librosa.feature.zero_crossing_rate(seg, frame_length=C.N_FFT, hop_length=C.HOP_LENGTH)
    cent = librosa.feature.spectral_centroid(y=seg, sr=sr, **kw)
    roll = librosa.feature.spectral_rolloff(y=seg, sr=sr, **kw)
    rms = librosa.feature.rms(y=seg, frame_length=C.N_FFT, hop_length=C.HOP_LENGTH)
    vec = np.concatenate([
        mfcc.mean(axis=1), mfcc.std(axis=1), delta.mean(axis=1),
        [zcr.mean(), zcr.std(), cent.mean(), cent.std(), roll.mean(), rms.mean(), rms.std()],
    ])
    return np.nan_to_num(vec).astype(np.float32)


N_HANDCRAFTED = 3 * C.N_MFCC + 7


def estimate_bpm(y: np.ndarray, sr: int = C.TARGET_SR) -> float | None:
    """Very rough heart-rate estimate from the envelope auto-correlation (40-200 bpm)."""
    if len(y) < 3 * sr:
        return None
    env = np.abs(hilbert(y))
    win = max(1, int(0.05 * sr))
    env = np.convolve(env, np.ones(win) / win, mode="same")
    env = env - env.mean()
    n = len(env)
    spec = np.fft.rfft(env, 2 * n)
    ac = np.fft.irfft(spec * np.conj(spec))[:n]
    lo, hi = int(sr * 60 / 200), min(int(sr * 60 / 40), n - 1)
    if hi <= lo or ac[0] <= 0:
        return None
    lag = lo + int(np.argmax(ac[lo:hi]))
    return round(60.0 * sr / lag, 1)


def audio_summary(y: np.ndarray, sr: int = C.TARGET_SR) -> dict:
    """Light-weight descriptors forwarded to the LLM as context."""
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    freqs = np.fft.rfftfreq(len(y), 1.0 / sr)
    band = (freqs >= 20) & (freqs <= 400)
    dom = float(freqs[band][np.argmax(spec[band])]) if band.any() else None
    return {
        "duration_s": round(len(y) / sr, 2),
        "rms_normalized": round(float(np.sqrt(np.mean(y ** 2))), 4),
        "dominant_frequency_hz": None if dom is None else round(dom, 1),
        "estimated_bpm": estimate_bpm(y, sr),
    }
