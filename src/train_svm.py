"""训练 SVM：在验证集上比较线性核与 RBF 核，并记录超参数，不接触测试集。"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from src.config import COMMANDS, MODELS_DIR, SEED, SVM_C_GRID, SVM_MAX_ITER, SVM_RBF_C_GRID
from src.features import build_split_cache, caches_exist, load_caches
from src.utils import ensure_dirs, save_json, set_seed


def _fit_linear(X_train, y_train, C: float) -> Pipeline:
    # dual=False 适合样本数 > 特征数的线性 SVM
    clf = LinearSVC(
        C=C,
        max_iter=SVM_MAX_ITER,
        dual=False,
        random_state=SEED,
    )
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", clf),
        ]
    )
    pipe.fit(X_train, y_train)
    return pipe


def _fit_rbf(X_train, y_train, C: float) -> Pipeline:
    clf = SVC(
        kernel="rbf",
        C=C,
        gamma="scale",
        cache_size=2000,
        random_state=SEED,
    )
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", clf),
        ]
    )
    pipe.fit(X_train, y_train)
    return pipe


def _eval(pipe: Pipeline, X, y) -> dict:
    pred = pipe.predict(X)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "report": classification_report(y, pred, target_names=COMMANDS, output_dict=True, zero_division=0),
        "confusion": confusion_matrix(y, pred).tolist(),
        "pred": pred,
    }


def main() -> int:
    if (MODELS_DIR.parent / "results" / "metrics" / "test_metrics.json").is_file():
        raise RuntimeError("本目录包含已冻结测试结果。为防止测试集调参，不覆盖已评估模型。请保留交付目录，在新的空输出目录中按预定协议从头复现。")
    set_seed()
    ensure_dirs()
    for split in ("train", "val"):
        if not caches_exist(split):
            build_split_cache(split)

    train = load_caches("train")
    val = load_caches("val")
    X_train, y_train = train["svm"], train["y"]
    X_val, y_val = val["svm"], val["y"]
    print(f"SVM 特征维度: {X_train.shape[1]}  训练 {len(y_train)}  验证 {len(y_val)}")

    records: list[dict] = []
    best: dict | None = None

    print("\n=== 线性核 LinearSVC，按验证集选择 C ===")
    for C in SVM_C_GRID:
        t0 = time.time()
        pipe = _fit_linear(X_train, y_train, C)
        metrics = _eval(pipe, X_val, y_val)
        elapsed = time.time() - t0
        rec = {
            "kernel": "linear",
            "C": C,
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
            "train_seconds": elapsed,
        }
        records.append(rec)
        print(f"  Linear C={C:<4}: val acc={metrics['accuracy']:.4f}  macro-F1={metrics['macro_f1']:.4f}  ({elapsed:.1f}s)")
        better_acc = best is None or metrics["accuracy"] > best["val_accuracy"] + 1e-12
        same_acc_better_f1 = (
            best is not None
            and abs(metrics["accuracy"] - best["val_accuracy"]) <= 1e-12
            and metrics["macro_f1"] > best["val_macro_f1"] + 1e-12
        )
        if better_acc or same_acc_better_f1:
            best = {
                "kernel": "linear",
                "C": C,
                "val_accuracy": metrics["accuracy"],
                "val_macro_f1": metrics["macro_f1"],
                "pipe": pipe,
                "val_metrics": {k: metrics[k] for k in ("accuracy", "macro_f1", "report", "confusion")},
            }

    print("\n=== RBF 核 SVC，按验证集选择 C（gamma=scale）===")
    for C in SVM_RBF_C_GRID:
        t0 = time.time()
        pipe = _fit_rbf(X_train, y_train, C)
        metrics = _eval(pipe, X_val, y_val)
        elapsed = time.time() - t0
        rec = {
            "kernel": "rbf",
            "C": C,
            "gamma": "scale",
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
            "train_seconds": elapsed,
        }
        records.append(rec)
        print(f"  RBF    C={C:<4}: val acc={metrics['accuracy']:.4f}  macro-F1={metrics['macro_f1']:.4f}  ({elapsed:.1f}s)")
        better_acc = best is None or metrics["accuracy"] > best["val_accuracy"] + 1e-12
        same_acc_better_f1 = (
            best is not None
            and abs(metrics["accuracy"] - best["val_accuracy"]) <= 1e-12
            and metrics["macro_f1"] > best["val_macro_f1"] + 1e-12
        )
        if better_acc or same_acc_better_f1:
            best = {
                "kernel": "rbf",
                "C": C,
                "gamma": "scale",
                "val_accuracy": metrics["accuracy"],
                "val_macro_f1": metrics["macro_f1"],
                "pipe": pipe,
                "val_metrics": {k: metrics[k] for k in ("accuracy", "macro_f1", "report", "confusion")},
            }

    assert best is not None
    print(f"\n验证集最优: kernel={best['kernel']}  C={best['C']}  acc={best['val_accuracy']:.4f}")

    # 用验证集做概率校准（不使用测试集），便于演示界面输出置信度。
    # sklearn 1.6+ 用 FrozenEstimator 代替已移除的 cv="prefit"。
    scaler = best["pipe"].named_steps["scaler"]
    clf = best["pipe"].named_steps["clf"]
    X_val_scaled = scaler.transform(X_val)
    calibrator = None
    try:
        from sklearn.frozen import FrozenEstimator

        calibrator = CalibratedClassifierCV(FrozenEstimator(clf), method="sigmoid")
        calibrator.fit(X_val_scaled, y_val)
    except Exception as exc:  # noqa: BLE001
        print(f"概率校准未启用（将在推理时用决策函数 softmax 作为置信度）：{exc}")

    bundle = {
        "scaler": scaler,
        "clf": clf,
        "calibrator": calibrator,
        "commands": COMMANDS,
        "kernel": best["kernel"],
        "C": best["C"],
        "gamma": best.get("gamma"),
        "seed": SEED,
        "feature": "mfcc20_delta_deltadelta_mean_std_max_median",
    }
    model_path = MODELS_DIR / "svm_best.joblib"
    joblib.dump(bundle, model_path)

    out = {
        "seed": SEED,
        "feature_dim": int(X_train.shape[1]),
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "search_records": records,
        "best": {
            "kernel": best["kernel"],
            "C": best["C"],
            "gamma": best.get("gamma"),
            "val_accuracy": best["val_accuracy"],
            "val_macro_f1": best["val_macro_f1"],
            "val_report": best["val_metrics"]["report"],
            "val_confusion": best["val_metrics"]["confusion"],
        },
        "note": "超参数仅根据验证集选择；测试集未参与调参或模型选择。最终分类器在训练集上拟合，概率校准仅使用验证集。",
        "model_path": "models/svm_best.joblib",
    }
    save_json(MODELS_DIR / "svm_train_log.json", out)
    print(f"模型已保存: {model_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
