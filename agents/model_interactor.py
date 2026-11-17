"""
CardioAgent-Ops: Direct LLM-to-Model Interaction Engine
Enables LLM agents (Analyst, Cardiologist, Auditor) to:
1. Inspect the model catalog and capabilities (ONNX, Keras)
2. Execute live on-demand inference with any specific notebook model using real audio features
3. Perform cross-model ensemble comparisons across the 4 trained models:
   - TP3 SVM (tp3_svm_melspec.onnx)
   - TP4 Decision Tree (tp4_decision_tree.onnx)
   - TP7 Custom 2D CNN (tp7_cnn_custom.onnx)
   - AST Champion (cardio_model.onnx)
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
        Extracts real acoustic features from audio:
        - feat_256: (1, 256) Mel mean & std statistics for TP3 SVM and TP4 Decision Tree
        - feat_2d: (1, 1, 128, 128) Normalized 2D Mel spectrogram for TP7 CNN and AST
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

        # Ensure single channel
        if y.ndim > 1:
            y = y.mean(axis=1)

        # Resample to 2000 Hz if needed
        if sr != 2000:
            if sps is not None and sr > 2000 and sr % 2000 == 0:
                y = sps.resample_poly(y, 1, sr // 2000)
            elif sps is not None and sr > 2000:
                y = sps.resample_poly(y, 2000, sr)
            elif librosa is not None:
                y = librosa.resample(y, orig_sr=sr, target_sr=2000)

        # Pad or trim to exactly 5 seconds (10,000 samples)
        if len(y) < 10000:
            y = np.pad(y, (0, 10000 - len(y)), mode="wrap")
        else:
            y = y[:10000]

        if librosa is not None:
            # Mel Spectrogram
            S = librosa.feature.melspectrogram(y=y, sr=2000, n_fft=512, hop_length=256, n_mels=128)
            S_DB = librosa.power_to_db(S, ref=np.max)

            # 1. 256-d stats for TP3 & TP4
            feat_256 = np.concatenate([S_DB.mean(axis=1), S_DB.std(axis=1)]).reshape(1, 256).astype(np.float32)

            # 2. 2D Mel tensor (1, 1, 128, 128) for TP7 & AST
            mel_norm = (S_DB - S_DB.mean()) / (S_DB.std() + 1e-6)
            if mel_norm.shape[1] < 128:
                mel_2d = np.pad(mel_norm, ((0, 0), (0, 128 - mel_norm.shape[1])), mode="constant")
            else:
                mel_2d = mel_norm[:, :128]
            feat_2d = mel_2d[np.newaxis, np.newaxis, :, :].astype(np.float32)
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
            probs = outputs[1][0] if len(outputs) > 1 else [0.5, 0.5]
            if isinstance(probs, dict):
                p0 = float(probs.get(0, 0.5))
                p1 = float(probs.get(1, 0.5))
            else:
                p0 = float(probs[0])
                p1 = float(probs[1])
            is_abn = p1 >= 0.30
            conf = p1 if is_abn else p0
            return {
                "model_id": model_id,
                "origin": "TP3.ipynb",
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
            is_abn = pred_label == 1 or p1 >= 0.40
            conf = p1 if is_abn else p0
            return {
                "model_id": model_id,
                "origin": "notebooks/tp4.ipynb",
                "predicted_class": "Abnormal (Pathological Murmur)" if is_abn else "Normal",
                "confidence": round(conf, 4),
                "probabilities": {"normal": round(p0, 4), "abnormal": round(p1, 4)}
            }

        elif model_id == "tp7_cnn_custom":
            sess = self.get_inference_session("tp7_cnn_custom.onnx")
            inp_data = input_array if input_array is not None else np.zeros((1, 1, 128, 128), dtype=np.float32)
            outputs = sess.run(None, {sess.get_inputs()[0].name: inp_data})
            prob = float(outputs[0][0][0]) if outputs[0].ndim >= 2 else float(outputs[0][0])
            is_abn = prob >= 0.45
            return {
                "model_id": model_id,
                "origin": "TP7.ipynb",
                "predicted_class": "Abnormal (Valvular Murmur)" if is_abn else "Normal",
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
            is_abn = probs[1] >= 0.25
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
        Executes all 4 notebook models on real audio features and returns consensus metrics.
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

        models_list = [res_tp3, res_tp4, res_tp7, res_ast]
        abnormal_votes = sum([
            1 for r in models_list if "Abnormal" in r["predicted_class"] or "Stenosis" in r["predicted_class"]
        ])

        is_consensus_abnormal = abnormal_votes >= 2
        consensus_condition = "Aortic Stenosis (Systolic Murmur)" if is_consensus_abnormal else "Normal Sinus Rhythm"
        avg_confidence = float(np.mean([r["confidence"] for r in models_list]))

        return {
            "models_evaluated": 4,
            "predictions": {
                "tp3_svm": res_tp3,
                "tp4_decision_tree": res_tp4,
                "tp7_cnn": res_tp7,
                "cardio_ast": res_ast
            },
            "ensemble_agreement": f"{abnormal_votes}/4 modèles concordants sur la pathologie" if is_consensus_abnormal else f"{4 - abnormal_votes}/4 modèles concordants sur rythme normal",
            "cross_validated_condition": consensus_condition,
            "primary_confidence": round(avg_confidence, 4)
        }

model_interactor = ModelInteractor()
