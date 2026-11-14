"""Mel-spectrogram and waveform generation utility for userinterface microservice."""
from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import librosa

from audio_engine import config as C
from audio_engine.features import load_audio, preprocess, mel_spectrogram, audio_summary


def compute_audio_visuals(audio_bytes_or_path: Union[bytes, str, Path]) -> dict:
    """Load audio, compute acoustic properties, and render dual Waveform + Mel-Spectrogram plots."""
    if isinstance(audio_bytes_or_path, (str, Path)):
        p = Path(audio_bytes_or_path)
        if not p.exists():
            raise FileNotFoundError(f"File not found: {p}")
        raw = load_audio(str(p), sr=C.TARGET_SR)
    else:
        raw = load_audio(audio_bytes_or_path, sr=C.TARGET_SR)

    if len(raw) < C.TARGET_SR:
        raise ValueError("Audio must be at least 1.0 second long")

    processed = preprocess(raw, sr=C.TARGET_SR)
    summary = audio_summary(processed, sr=C.TARGET_SR)
    duration_s = len(processed) / C.TARGET_SR
    time_axis = np.linspace(0, duration_s, len(processed))

    # Compute full log-Mel spectrogram
    mel = librosa.feature.melspectrogram(
        y=processed,
        sr=C.TARGET_SR,
        n_fft=C.N_FFT,
        hop_length=C.HOP_LENGTH,
        n_mels=C.N_MELS,
        fmin=C.FMIN,
        fmax=C.TARGET_SR / 2.0,
        power=2.0
    )
    mel_db = librosa.power_to_db(mel, ref=np.max, top_db=80.0)

    # Style: Dark Medical UI theme
    plt.style.use("dark_background")
    fig, (ax_wave, ax_mel) = plt.subplots(2, 1, figsize=(10, 5.2), gridspec_kw={"height_ratios": [1, 2]})
    fig.patch.set_facecolor("#0f172a")

    # 1. Waveform plot
    ax_wave.set_facecolor("#1e293b")
    ax_wave.plot(time_axis, processed, color="#38bdf8", lw=0.9, alpha=0.9)
    ax_wave.set_xlim(0, duration_s)
    ax_wave.set_ylabel("Amplitude", fontsize=9, color="#94a3b8")
    ax_wave.set_title("Heart Sound Waveform (Time Domain)", fontsize=11, color="#f8fafc", pad=6)
    ax_wave.tick_params(colors="#94a3b8", labelsize=8)
    ax_wave.grid(True, linestyle="--", alpha=0.2, color="#64748b")

    # 2. Mel-Spectrogram plot
    ax_mel.set_facecolor("#1e293b")
    extent = [0, duration_s, C.FMIN, C.TARGET_SR / 2.0]
    img = ax_mel.imshow(
        mel_db,
        origin="lower",
        aspect="auto",
        cmap="magma",
        extent=extent,
        vmin=-80,
        vmax=0
    )
    ax_mel.set_xlim(0, duration_s)
    ax_mel.set_ylim(C.FMIN, 400.0)  # Focus on heart sound frequency band (20 - 400 Hz)
    ax_mel.set_xlabel("Time (seconds)", fontsize=9, color="#94a3b8")
    ax_mel.set_ylabel("Frequency (Hz)", fontsize=9, color="#94a3b8")
    ax_mel.set_title(f"Log Mel-Spectrogram ({C.N_MELS} Mel Bins, 25-400 Hz Heart Sound Range)", fontsize=11, color="#f8fafc", pad=6)
    ax_mel.tick_params(colors="#94a3b8", labelsize=8)

    # Colorbar
    cbar = fig.colorbar(img, ax=ax_mel, orientation="horizontal", pad=0.22, shrink=0.7)
    cbar.set_label("Intensity (dB)", color="#94a3b8", fontsize=8)
    cbar.ax.tick_params(colors="#94a3b8", labelsize=7)

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)

    image_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    return {
        "summary": summary,
        "spectrogram_image_base64": f"data:image/png;base64,{image_b64}",
        "duration_s": summary.get("duration_s", round(duration_s, 2)),
        "estimated_bpm": summary.get("estimated_bpm"),
        "dominant_frequency_hz": summary.get("dominant_frequency_hz"),
        "rms_normalized": summary.get("rms_normalized")
    }

