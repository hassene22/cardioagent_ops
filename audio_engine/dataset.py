"""Dataset discovery, file-level split, augmentation / re-balancing and array building."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C
from .features import (handcrafted_features, load_audio, mel_spectrogram, preprocess,
                       segment_signal)

logger = logging.getLogger(__name__)


@dataclass
class Arrays:
    mel: np.ndarray      # (N, 1, N_MELS, frames)  -> CNN / ResNet / Transformer-CNN
    feat: np.ndarray     # (N, 67)                  -> Decision Tree / SVM
    y: np.ndarray        # (N,)
    groups: np.ndarray   # source-file index (N,)


def scan_dataset(data_dir: str | Path = C.DATA_DIR) -> pd.DataFrame:
    """Scan <data_dir>/train/normal and <data_dir>/train/abnormal for .wav files."""
    root = Path(data_dir) / "train"
    rows = []
    for label, cls in enumerate(C.CLASS_NAMES):
        folder = root / cls
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing folder: {folder} (expected train/normal and train/abnormal)")
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix.lower() == ".wav":
                rows.append((str(p), label, cls))
    df = pd.DataFrame(rows, columns=["path", "label", "class_name"])
    if df.empty:
        raise ValueError(f"No .wav file found under {root}")
    return df


def split_files(df: pd.DataFrame, test_size: float = 0.2, val_size: float = 0.15,
                seed: int = C.SEED):
    """Stratified split BY FILE (no segment of one recording leaks across splits)."""
    train_val, test = train_test_split(df, test_size=test_size, stratify=df["label"], random_state=seed)
    rel_val = val_size / (1.0 - test_size)
    train, val = train_test_split(train_val, test_size=rel_val, stratify=train_val["label"], random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def compute_copies(train_df: pd.DataFrame, max_copies: int = 4) -> dict[int, int]:
    """Number of augmented copies per file of the minority class (re-balancing)."""
    counts = train_df["label"].value_counts()
    if len(counts) < 2:
        return {}
    minority, majority = counts.idxmin(), counts.idxmax()
    ratio = int(round(counts[majority] / counts[minority])) - 1
    return {int(minority): int(min(max_copies, max(0, ratio)))}


def augment_waveform(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Circular time shift (up to 20 %) + gaussian noise (20-35 dB SNR)."""
    out = np.roll(y, int(rng.integers(-len(y) // 5, len(y) // 5 + 1)))
    snr_db = rng.uniform(20, 35)
    power = float(np.mean(out ** 2)) + 1e-12
    noise = rng.normal(0, np.sqrt(power / (10 ** (snr_db / 10))), size=out.shape)
    return (out + noise).astype(np.float32)


def build_arrays(df: pd.DataFrame, copies: dict[int, int] | None = None,
                 seed: int = C.SEED) -> Arrays:
    rng = np.random.default_rng(seed)
    mels, feats, labels, groups = [], [], [], []
    for gid, row in enumerate(df.itertuples(index=False)):
        try:
            y = load_audio(row.path)
        except Exception as exc:                       # corrupted file -> skip, never crash
            logger.warning("Skipping %s: %s", row.path, exc)
            continue
        if len(y) < C.TARGET_SR // 2:
            logger.warning("Skipping %s: shorter than 0.5 s", row.path)
            continue
        variants = [y] + [augment_waveform(y, rng) for _ in range((copies or {}).get(int(row.label), 0))]
        for v in variants:
            for seg in segment_signal(preprocess(v)):
                mels.append(mel_spectrogram(seg))
                feats.append(handcrafted_features(seg))
                labels.append(int(row.label))
                groups.append(gid)
    if not mels:
        raise ValueError("No usable audio segment could be built")
    return Arrays(mel=np.asarray(mels, dtype=np.float32)[:, None, :, :],
                  feat=np.asarray(feats, dtype=np.float32),
                  y=np.asarray(labels, dtype=np.int64),
                  groups=np.asarray(groups, dtype=np.int64))
