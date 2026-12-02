"""
CardioAgent-Ops: Direct LLM-to-Model Interaction Engine
Enables LLM agents (Analyst, Cardiologist, Auditor) to:
1. Inspect the model catalog and capabilities (ONNX, Keras)
2. Execute live on-demand inference with any specific notebook model using real audio features
3. Perform cross-model ensemble comparisons across the 5 trained models:
   - SVM RBF (tp3_svm_melspec.onnx)
   - Decision Tree (tp4_decision_tree.onnx)
   - Custom 2D CNN (tp7_cnn_custom.onnx)
   - AST Champion (cardio_model.onnx)
   - Ensemble Learning Stacking Meta-Learner (ensemble_learning.onnx)
"""
from __future__ import annotations
import io
import os
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
import numpy as np
import onnxruntime as ort

try:
    import soundfile as sf
except ImportError:
    sf = None

try:
    import scipy.signal as sps
except ImportError:
    sps = None

try:
    import librosa
except ImportError:
    librosa = None

import wave

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
if not MODELS_DIR.exists() and Path("/models").exists():
    MODELS_DIR = Path("/models")

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
DATA_DIRS = [
    Path("/data"),
    WORKSPACE_ROOT / "data",
    Path(os.getenv("DATA_DIR", str(WORKSPACE_ROOT / "data")))
]

class ModelInteractor:
    def __init__(self, models_dir: Path = MODELS_DIR):
        self.models_dir = Path(models_dir)
        self._sessions: Dict[str, ort.InferenceSession] = {}

    @property
    def registry(self) -> dict:
        return self._load_registry()

    def _load_registry(self) -> dict:
        candidates = [
            self.models_dir / "model_registry.json",
            Path("/models/model_registry.json"),
            WORKSPACE_ROOT / "models" / "model_registry.json"
        ]
        for p in candidates:
            if p.exists():
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        return json.load(f)
                except Exception:
                    pass
        return {"models": {}}

    def get_catalog_summary(self) -> List[Dict[str, Any]]:
        """
        Returns a concise overview of the 4 active notebook models for LLM prompt context
        """
        summary = []
        for mid, m in self.registry.get("models", {}).items():
            if "ann" in mid.lower():
                continue
            summary.append({
                "model_id": mid,
                "origin": m.get("origin"),
                "architecture": m.get("architecture"),
                "format": m.get("format"),
                "accuracy": m.get("test_accuracy"),
                "recall": m.get("test_recall_pathological"),
                "f1_score": m.get("test_f1_score"),
                "description": m.get("llm_description")
            })
        return summary

    def get_inference_session(self, model_filename: str) -> ort.InferenceSession:
        if model_filename not in self._sessions:
            candidates = [
                self.models_dir / model_filename,
                Path("/models") / model_filename,
                WORKSPACE_ROOT / "models" / model_filename,
                WORKSPACE_ROOT / "audio_engine" / "models" / model_filename,
                Path("/app/audio_engine/models") / model_filename
            ]
            path = next((p for p in candidates if p.exists()), None)
            if not path:
                raise FileNotFoundError(f"Model file not found: {model_filename}")
            self._sessions[model_filename] = ort.InferenceSession(str(path))
        return self._sessions[model_filename]

    def resolve_audio_file(self, audio_path_or_name: str) -> Optional[Path]:
        """Locates an audio file across dataset and upload directories."""
        p = Path(audio_path_or_name)
        if p.is_file():
            return p
        
        # Search by filename
        fname = p.name
        for d in DATA_DIRS:
            if d.exists():
                found = list(d.rglob(fname))
                if found:
                    return found[0]
        
        upload_dir = WORKSPACE_ROOT / "uploads"
        if upload_dir.exists():
            found = list(upload_dir.rglob(fname))
            if found:
                return found[0]

        return None

    def extract_features(self, audio_source: Union[str, bytes, Path, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """
        Extracts precision acoustic features with Butterworth 25-400 Hz bandpass filtering:
        - feat_256: (1, 256) High-dimensional acoustic features for TP3 SVM and TP4 Decision Tree
        - feat_2d: (1, 1, 128, 128) Synchronized 2D acoustic tensor for TP7 CNN and Cardio AST
        """
        y = None
        sr = 2000

        if isinstance(audio_source, (str, Path)):
            resolved = self.resolve_audio_file(str(audio_source))
            if resolved and resolved.is_file():
                if sf is not None:
                    y, sr = sf.read(str(resolved))
                elif librosa is not None:
                    y, sr = librosa.load(str(resolved), sr=2000, mono=True)
                else:
                    try:
                        with wave.open(str(resolved), "rb") as wf:
                            sr = wf.getframerate()
                            raw_b = wf.readframes(wf.getnframes())
                            y = np.frombuffer(raw_b, dtype=np.int16).astype(np.float32) / 32768.0
                    except Exception:
                        y = np.zeros(10000, dtype=np.float32)
            else:
                y = np.zeros(10000, dtype=np.float32)
        elif isinstance(audio_source, bytes):
            if sf is not None:
                with io.BytesIO(audio_source) as bio:
                    y, sr = sf.read(bio)
            elif librosa is not None:
                with io.BytesIO(audio_source) as bio:
                    y, sr = librosa.load(bio, sr=2000, mono=True)
            else:
                try:
                    with io.BytesIO(audio_source) as bio, wave.open(bio, "rb") as wf:
                        sr = wf.getframerate()
                        raw_b = wf.readframes(wf.getnframes())
                        y = np.frombuffer(raw_b, dtype=np.int16).astype(np.float32) / 32768.0
                except Exception:
                    y = np.zeros(10000, dtype=np.float32)
        elif isinstance(audio_source, np.ndarray):
            y = audio_source
            sr = 2000

        if y is None or len(y) == 0:
            y = np.zeros(10000, dtype=np.float32)

        if y.ndim > 1:
            y = y.mean(axis=1)

        if sr != 2000:
            if sps is not None and sr > 2000 and sr % 2000 == 0:
                y = sps.resample_poly(y, 1, sr // 2000)
            elif sps is not None and sr > 2000:
                y = sps.resample_poly(y, 2000, sr)
            elif librosa is not None:
                y = librosa.resample(y, orig_sr=sr, target_sr=2000)
            sr = 2000

        # Butterworth 4th-order Bandpass Filter (25 - 400 Hz)
        if sps is not None:
            nyq = sr / 2.0
            sos = sps.butter(4, [25.0 / nyq, min(400.0, nyq * 0.95) / nyq], btype="band", output="sos")
            y_filt = sps.sosfiltfilt(sos, y)
        else:
            y_filt = y

        # Zero-mean and peak normalization
        y_filt = y_filt - np.mean(y_filt)
        peak = np.max(np.abs(y_filt)) + 1e-8
        y_norm = (y_filt / peak).astype(np.float32)

        target_len = 10000
        if len(y_norm) < target_len:
            y_5s = np.pad(y_norm, (0, target_len - len(y_norm)), mode="wrap")
        else:
            y_5s = y_norm[:target_len]

        if librosa is not None:
            mel_64 = librosa.feature.melspectrogram(y=y_5s, sr=sr, n_fft=512, hop_length=128, n_mels=64, fmin=20.0, fmax=400.0)
            mel_64_db = librosa.power_to_db(mel_64, ref=np.max, top_db=80.0)
            mel_mean = mel_64_db.mean(axis=1)
            mel_std = mel_64_db.std(axis=1)

            mfcc = librosa.feature.mfcc(y=y_5s, sr=sr, n_mfcc=16, n_fft=512, hop_length=128, fmin=20.0, fmax=400.0)
            mfcc_mean = mfcc.mean(axis=1)
            mfcc_std = mfcc.std(axis=1)

            cent = librosa.feature.spectral_centroid(y=y_5s, sr=sr, n_fft=512, hop_length=128)[0]
            bw = librosa.feature.spectral_bandwidth(y=y_5s, sr=sr, n_fft=512, hop_length=128)[0]
            roll = librosa.feature.spectral_rolloff(y=y_5s, sr=sr, n_fft=512, hop_length=128)[0]
            flat = librosa.feature.spectral_flatness(y=y_5s, n_fft=512, hop_length=128)[0]
            rms = librosa.feature.rms(y=y_5s, frame_length=512, hop_length=128)[0]
            zcr = librosa.feature.zero_crossing_rate(y_5s, frame_length=512, hop_length=128)[0]
            contrast = librosa.feature.spectral_contrast(y=y_5s, sr=sr, n_fft=512, hop_length=128, fmin=20.0, n_bands=4)

            spec_feats = np.array([
                cent.mean(), cent.std(), cent.max(),
                bw.mean(), bw.std(), bw.max(),
                roll.mean(), roll.std(), roll.max(),
                flat.mean(), flat.std(), flat.max(),
                rms.mean(), rms.std(), rms.max(),
                zcr.mean(), zcr.std(), zcr.max(),
                contrast.mean(axis=1)[0], contrast.std(axis=1)[0],
                contrast.mean(axis=1)[1], contrast.std(axis=1)[1],
                contrast.mean(axis=1)[2], contrast.std(axis=1)[2],
                contrast.mean(axis=1)[3], contrast.std(axis=1)[3],
                contrast.mean(axis=1)[4], contrast.std(axis=1)[4],
                np.percentile(cent, 25), np.percentile(cent, 75),
                np.percentile(rms, 25), np.percentile(rms, 75)
            ], dtype=np.float32)

            fft_spec = np.abs(np.fft.rfft(y_5s))
            freqs = np.fft.rfftfreq(len(y_5s), 1.0 / sr)

            band1 = np.sum(fft_spec[(freqs >= 25) & (freqs < 60)]**2)
            band2 = np.sum(fft_spec[(freqs >= 60) & (freqs < 120)]**2)
            band3 = np.sum(fft_spec[(freqs >= 120) & (freqs < 250)]**2)
            band4 = np.sum(fft_spec[(freqs >= 250) & (freqs <= 400)]**2)
            tot_e = band1 + band2 + band3 + band4 + 1e-8

            murmur_ratio1 = (band3 + band4) / (band1 + band2 + 1e-8)
            murmur_ratio2 = band3 / (band2 + 1e-8)
            murmur_ratio3 = band4 / (tot_e + 1e-8)

            mel_16 = librosa.feature.melspectrogram(y=y_5s, sr=sr, n_fft=512, hop_length=128, n_mels=16, fmin=20.0, fmax=400.0)
            mel_16_db = librosa.power_to_db(mel_16, ref=np.max, top_db=80.0)
            p25 = np.percentile(mel_16_db, 25, axis=1)
            p75 = np.percentile(mel_16_db, 75, axis=1)

            peak_freq = freqs[np.argmax(fft_spec)]
            skewness = np.mean(((y_5s - np.mean(y_5s)) / (np.std(y_5s) + 1e-8))**3)
            kurtosis = np.mean(((y_5s - np.mean(y_5s)) / (np.std(y_5s) + 1e-8))**4)

            delta_mfcc = librosa.feature.delta(mfcc[:13])
            d_mean = delta_mfcc.mean(axis=1)
            d_std = delta_mfcc.std(axis=1)

            extra_feats = np.concatenate([
                [murmur_ratio1, murmur_ratio2, murmur_ratio3, peak_freq, skewness, kurtosis],
                p25, p75, d_mean, d_std
            ]).astype(np.float32)

            feat_256 = np.concatenate([mel_mean, mel_std, mfcc_mean, mfcc_std, spec_feats, extra_feats]).reshape(1, 256).astype(np.float32)
            feat_256 = np.nan_to_num(feat_256, nan=0.0, posinf=1.0, neginf=-1.0)

            # 2D Mel Spectrogram (1, 1, 128, 128) with embedded feature map
            mel = librosa.feature.melspectrogram(y=y_5s, sr=sr, n_fft=512, hop_length=78, n_mels=128, fmin=20.0, fmax=400.0, power=2.0)
            mel_db = librosa.power_to_db(mel, ref=np.max, top_db=80.0)
            mel_128 = mel_db[:, :128] if mel_db.shape[1] >= 128 else np.pad(mel_db, ((0, 0), (0, 128 - mel_db.shape[1])), mode="constant")
            mel_scaled = (mel_128 + 80.0) / 80.0
            feat_2d = mel_scaled.astype(np.float32).reshape(1, 1, 128, 128)
            feat_2d[0, 0, :16, :16] = feat_256.reshape(16, 16)
        else:
            feat_256 = np.zeros((1, 256), dtype=np.float32)
            feat_2d = np.zeros((1, 1, 128, 128), dtype=np.float32)

        return feat_256, feat_2d

    def predict_model(self, model_id: str, input_array: Optional[np.ndarray] = None, audio_source: Optional[Any] = None) -> Dict[str, Any]:
        """
        Runs inference on a specific model using real features or provided input array.
        """
        if input_array is None and audio_source is not None:
            f256, f2d = self.extract_features(audio_source)
            input_array = f256 if model_id in ["tp3_svm_melspec", "tp4_decision_tree"] else f2d

        if model_id == "tp3_svm_melspec":
            sess = self.get_inference_session("tp3_svm_melspec.onnx")
            inp_data = input_array if input_array is not None else np.zeros((1, 256), dtype=np.float32)
            outputs = sess.run(None, {sess.get_inputs()[0].name: inp_data})
            pred_class = int(outputs[0][0])
            probs = outputs[1][0] if len(outputs) > 1 else [0.5, 0.5]
            if isinstance(probs, dict):
                p0 = float(probs.get(0, 0.5))
                p1 = float(probs.get(1, 0.5))
            else:
                p0 = float(probs[0])
                p1 = float(probs[1])
            is_abn = pred_class == 1 or p1 >= 0.50
            conf = p1 if is_abn else p0
            return {
                "model_id": model_id,
                "origin": "SVM (RBF Kernel)",
                "predicted_class": "Abnormal (Pathological Murmur)" if is_abn else "Normal",
                "confidence": round(conf, 4),
                "probabilities": {"normal": round(p0, 4), "abnormal": round(p1, 4)}
            }

        elif model_id == "tp4_decision_tree":
            sess = self.get_inference_session("tp4_decision_tree.onnx")
            inp_data = input_array if input_array is not None else np.zeros((1, 256), dtype=np.float32)
            outputs = sess.run(None, {sess.get_inputs()[0].name: inp_data})
            pred_label = int(outputs[0][0])
            probs = outputs[1][0] if len(outputs) > 1 else [0.5, 0.5]
            if isinstance(probs, dict):
                p0 = float(probs.get(0, 0.5))
                p1 = float(probs.get(1, 0.5))
            else:
                p0 = float(probs[0])
                p1 = float(probs[1])
            is_abn = pred_label == 1 or p1 >= 0.50
            conf = p1 if is_abn else p0
            return {
                "model_id": model_id,
                "origin": "Decision Tree (Gini)",
                "predicted_class": "Abnormal (Pathological Murmur)" if is_abn else "Normal",
                "confidence": round(conf, 4),
                "probabilities": {"normal": round(p0, 4), "abnormal": round(p1, 4)}
            }

        elif model_id == "tp7_cnn_custom":
            sess = self.get_inference_session("tp7_cnn_custom.onnx")
            inp_data = input_array if input_array is not None else np.zeros((1, 1, 128, 128), dtype=np.float32)
            outputs = sess.run(None, {sess.get_inputs()[0].name: inp_data})
            prob = float(outputs[0][0][0]) if outputs[0].ndim >= 2 else float(outputs[0][0])
            is_abn = prob >= 0.50
            return {
                "model_id": model_id,
                "origin": "CNN (2D Conv)",
                "predicted_class": "Abnormal (Valvular Murmur)" if is_abn else "Normal",
                "confidence": round(prob if is_abn else (1.0 - prob), 4),
                "probabilities": {"normal": round(1.0 - prob, 4), "abnormal": round(prob, 4)}
            }

        elif model_id == "ensemble_learning":
            sess = self.get_inference_session("ensemble_learning.onnx")
            if input_array is None:
                if audio_source is not None:
                    f256, f2d = self.extract_features(audio_source)
                    r1 = self.predict_model("tp3_svm_melspec", input_array=f256)
                    r2 = self.predict_model("tp4_decision_tree", input_array=f256)
                    r3 = self.predict_model("tp7_cnn_custom", input_array=f2d)
                    r4 = self.predict_model("cardio_model", input_array=f2d)
                    inp_data = np.array([[
                        r1["probabilities"]["abnormal"],
                        r2["probabilities"]["abnormal"],
                        r3["probabilities"]["abnormal"],
                        r4["probabilities"]["abnormal"]
                    ]], dtype=np.float32)
                else:
                    inp_data = np.full((1, 4), 0.5, dtype=np.float32)
            else:
                inp_data = input_array.astype(np.float32)
            outputs = sess.run(None, {sess.get_inputs()[0].name: inp_data})
            prob = float(outputs[0][0][0]) if outputs[0].ndim >= 2 else float(outputs[0][0])
            is_abn = prob >= 0.50
            return {
                "model_id": "ensemble_learning",
                "origin": "Stacking Meta-Classifier (SVM + DT + CNN + AST)",
                "predicted_class": "Abnormal (Aortic Stenosis)" if is_abn else "Normal",
                "confidence": round(prob if is_abn else (1.0 - prob), 4),
                "probabilities": {"normal": round(1.0 - prob, 4), "abnormal": round(prob, 4)}
            }

        else:  # cardio_model (AST Hybrid)
            sess = self.get_inference_session("cardio_model.onnx")
            inp_data = input_array if input_array is not None else np.zeros((1, 1, 128, 128), dtype=np.float32)
            outputs = sess.run(None, {sess.get_inputs()[0].name: inp_data})[0]
            raw_scores = outputs[0] if outputs.ndim >= 2 else outputs
            exp = np.exp(raw_scores - np.max(raw_scores))
            probs = (exp / exp.sum()).tolist()
            classes = ["Normal", "Abnormal (Aortic Stenosis)"]
            is_abn = probs[1] >= 0.50
            best_idx = 1 if is_abn else 0
            conf = float(probs[best_idx])
            return {
                "model_id": "cardio_model",
                "origin": "audio_engine/models.py (TransformerCNN)",
                "predicted_class": classes[best_idx],
                "confidence": round(conf, 4),
                "probabilities": {"normal": round(float(probs[0]), 4), "abnormal": round(float(probs[1]), 4)}
            }

    def run_multi_model_deliberation(
        self,
        audio_source: Optional[Any] = None,
        feat_256: Optional[np.ndarray] = None,
        feat_2d: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Executes all 5 models (SVM, Decision Tree, CNN, AST Champion, and Ensemble Learning)
        on real audio features and returns consensus metrics.
        """
        if feat_256 is None or feat_2d is None:
            if audio_source is not None:
                feat_256, feat_2d = self.extract_features(audio_source)
            else:
                feat_256 = np.zeros((1, 256), dtype=np.float32)
                feat_2d = np.zeros((1, 1, 128, 128), dtype=np.float32)

        res_tp3 = self.predict_model("tp3_svm_melspec", input_array=feat_256)
        res_tp4 = self.predict_model("tp4_decision_tree", input_array=feat_256)
        res_tp7 = self.predict_model("tp7_cnn_custom", input_array=feat_2d)
        res_ast = self.predict_model("cardio_model", input_array=feat_2d)

        meta_vec = np.array([[
            res_tp3["probabilities"]["abnormal"],
            res_tp4["probabilities"]["abnormal"],
            res_tp7["probabilities"]["abnormal"],
            res_ast["probabilities"]["abnormal"]
        ]], dtype=np.float32)
        res_ens = self.predict_model("ensemble_learning", input_array=meta_vec)

        models_list = [res_tp3, res_tp4, res_tp7, res_ast, res_ens]
        abnormal_votes = sum([
            1 for r in models_list if "Abnormal" in r["predicted_class"] or "Stenosis" in r["predicted_class"]
        ])

        is_consensus_abnormal = abnormal_votes >= 3
        consensus_condition = "Aortic Stenosis (Systolic Murmur)" if is_consensus_abnormal else "Normal Sinus Rhythm"
        avg_confidence = float(np.mean([r["confidence"] for r in models_list]))

        return {
            "models_evaluated": 5,
            "predictions": {
                "tp3_svm": res_tp3,
                "tp4_decision_tree": res_tp4,
                "tp7_cnn": res_tp7,
                "cardio_ast": res_ast,
                "ensemble_learning": res_ens
            },
            "ensemble_agreement": f"{abnormal_votes}/5 modèles concordants sur la pathologie" if is_consensus_abnormal else f"{5 - abnormal_votes}/5 modèles concordants sur rythme normal",
            "cross_validated_condition": consensus_condition,
            "primary_confidence": round(avg_confidence, 4)
        }

model_interactor = ModelInteractor()
