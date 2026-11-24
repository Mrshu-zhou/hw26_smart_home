"""加载已训练模型并对波形或特征做推理（供评估、错误分析与演示共用）。"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import torch

from src.audio import load_waveform, logmel_spectrogram, mfcc_stat_vector
from src.config import COMMANDS, MODELS_DIR
from src.train_cnn import SmallCNN


class SVMPredictor:
    def __init__(self, path: Path | None = None):
        path = path or (MODELS_DIR / "svm_best.joblib")
        if not path.is_file():
            raise FileNotFoundError(f"未找到 SVM 模型 {path}，请先运行 python -m src.train_svm")
        bundle = joblib.load(path)
        self.scaler = bundle["scaler"]
        self.clf = bundle["clf"]
        self.calibrator = bundle.get("calibrator")
        self.commands = list(bundle.get("commands", COMMANDS))
        self.kernel = bundle.get("kernel")
        self.C = bundle.get("C")

    def predict_features(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Xs = self.scaler.transform(X)
        pred = self.clf.predict(Xs)
        if self.calibrator is not None:
            proba = self.calibrator.predict_proba(Xs)
        elif hasattr(self.clf, "predict_proba"):
            proba = self.clf.predict_proba(Xs)
        else:
            scores = self.clf.decision_function(Xs)
            if scores.ndim == 1:
                scores = np.stack([-scores, scores], axis=1)
            scores = scores - scores.max(axis=1, keepdims=True)
            exp = np.exp(scores)
            proba = exp / exp.sum(axis=1, keepdims=True)
        return pred, proba

    def predict_wave(self, y: np.ndarray) -> tuple[str, float, np.ndarray]:
        feat = mfcc_stat_vector(y)[None, :]
        pred, proba = self.predict_features(feat)
        idx = int(pred[0])
        return self.commands[idx], float(proba[0, idx]), proba[0]


class CNNPredictor:
    def __init__(self, path: Path | None = None):
        path = path or (MODELS_DIR / "cnn_best.pt")
        if not path.is_file():
            raise FileNotFoundError(f"未找到 CNN 模型 {path}，请先运行 python -m src.train_cnn")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.commands = list(ckpt.get("commands", COMMANDS))
        self.model = SmallCNN(n_classes=len(self.commands))
        self.model.load_state_dict(ckpt["model"])
        self.model.to(self.device)
        self.model.eval()

    def predict_logmel(self, logmel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if logmel.ndim == 2:
            tensor = torch.from_numpy(logmel).unsqueeze(0).unsqueeze(0)
        elif logmel.ndim == 3:
            tensor = torch.from_numpy(logmel).unsqueeze(1)
        else:
            raise ValueError(f"logmel 形状异常: {logmel.shape}")
        tensor = tensor.to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            proba = torch.softmax(logits, dim=1).cpu().numpy()
        pred = proba.argmax(axis=1)
        return pred, proba

    def predict_wave(self, y: np.ndarray) -> tuple[str, float, np.ndarray]:
        feat = logmel_spectrogram(y)
        pred, proba = self.predict_logmel(feat)
        idx = int(pred[0])
        return self.commands[idx], float(proba[0, idx]), proba[0]


def predict_file(path: str | Path, model: str = "cnn") -> dict:
    y = load_waveform(path)
    if model == "svm":
        predictor = SVMPredictor()
    else:
        predictor = CNNPredictor()
    label, conf, proba = predictor.predict_wave(y)
    return {
        "label": label,
        "confidence": conf,
        "proba": {name: float(p) for name, p in zip(predictor.commands, proba)},
    }
