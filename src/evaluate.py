"""在独立测试集上评估一次：准确率、逐类指标、混淆矩阵与对照表。"""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_recall_fscore_support

from src.config import COMMANDS, FIGURES_DIR, METRICS_DIR
from src.features import build_split_cache, caches_exist, load_caches
from src.predict import CNNPredictor, SVMPredictor
from src.train_cnn import SmallCNN  # noqa: F401  确保模型类可被加载
from src.utils import ensure_dirs, save_json, setup_matplotlib


def _plot_confusion(cm: np.ndarray, title: str, path, normalize: bool) -> None:
    data = cm.astype(np.float64)
    if normalize:
        row = data.sum(axis=1, keepdims=True)
        data = np.divide(data, row, out=np.zeros_like(data), where=row != 0)
    fig, ax = plt.subplots(figsize=(7.2, 6.2), constrained_layout=True)
    im = ax.imshow(data, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_xticks(range(len(COMMANDS)))
    ax.set_yticks(range(len(COMMANDS)))
    ax.set_xticklabels(COMMANDS, rotation=45, ha="right")
    ax.set_yticklabels(COMMANDS)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(title)
    thresh = data.max() / 2.0 if data.size else 0.5
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            text = f"{data[i, j]:.2f}" if normalize else f"{int(cm[i, j])}"
            ax.text(j, i, text, ha="center", va="center", color="white" if data[i, j] > thresh else "black", fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def _plot_training_curves() -> None:
    from pathlib import Path

    from src.config import MODELS_DIR
    from src.utils import load_json

    log_path = MODELS_DIR / "cnn_train_log.json"
    if not log_path.is_file():
        return
    log = load_json(log_path)
    hist = log["history"]
    epochs = hist["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axes[0].plot(epochs, hist["train_loss"], label="训练", color="#1f4e79")
    axes[0].plot(epochs, hist["val_loss"], label="验证", color="#c45911")
    axes[0].set_xlabel("轮次")
    axes[0].set_ylabel("交叉熵损失")
    axes[0].set_title("CNN 训练 / 验证损失")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(epochs, hist["train_acc"], label="训练", color="#1f4e79")
    axes[1].set_xlabel("轮次")
    axes[1].set_ylabel("准确率")
    axes[1].plot(epochs, hist["val_acc"], label="验证", color="#c45911")
    axes[1].set_title("CNN 训练 / 验证准确率")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    fig.savefig(FIGURES_DIR / "cnn_training_curves.png")
    plt.close(fig)


def _metrics_block(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> dict:
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(COMMANDS))), zero_division=0
    )
    per_class = []
    for i, name in enumerate(COMMANDS):
        per_class.append(
            {
                "label": name,
                "precision": float(prec[i]),
                "recall": float(rec[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
        )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(COMMANDS))))
    block = {
        "model": model_name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "per_class": per_class,
        "report": classification_report(y_true, y_pred, target_names=COMMANDS, output_dict=True, zero_division=0),
        "confusion": cm.tolist(),
    }
    return block


def main() -> int:
    # Once-only holdout evaluation. Never silently overwrite a prior result.
    from src.config import MODELS_DIR
    import hashlib
    import json
    lock = METRICS_DIR / "test_metrics.json"
    if lock.is_file():
        saved = json.loads(lock.read_text(encoding="utf-8"))
        expected = saved.get("model_sha256", {})
        for name, digest in expected.items():
            actual = hashlib.sha256((MODELS_DIR / name).read_bytes()).hexdigest()
            if actual != digest:
                raise RuntimeError("模型已变化，禁止重用既有测试集做反复评估。请保留原结果；新实验使用独立输出目录并预先确定协议。")
        print("独立测试已完成，直接读取已保存结果，不重复推理：")
        for name in ("svm", "cnn"):
            print(name, saved[name]["accuracy"], saved[name]["macro_f1"])
        return 0
    setup_matplotlib()
    ensure_dirs()
    if not caches_exist("test"):
        build_split_cache("test")
    test = load_caches("test")
    y_true = test["y"]

    svm = SVMPredictor()
    svm_pred, svm_proba = svm.predict_features(test["svm"])
    cnn = CNNPredictor()
    cnn_pred, cnn_proba = cnn.predict_logmel(test["logmel"])

    svm_block = _metrics_block(y_true, svm_pred, "SVM")
    cnn_block = _metrics_block(y_true, cnn_pred, "SmallCNN")

    # 对照表
    compare = pd.DataFrame(
        [
            {"model": "SVM", "kernel_or_arch": f"{svm.kernel}, C={svm.C}", "test_accuracy": svm_block["accuracy"], "test_macro_f1": svm_block["macro_f1"], "test_weighted_f1": svm_block["weighted_f1"]},
            {"model": "SmallCNN", "kernel_or_arch": "3×Conv + GAP + FC", "test_accuracy": cnn_block["accuracy"], "test_macro_f1": cnn_block["macro_f1"], "test_weighted_f1": cnn_block["weighted_f1"]},
        ]
    )
    compare.to_csv(METRICS_DIR / "compare_test.csv", index=False, float_format="%.4f")

    per_class_rows = []
    for block in (svm_block, cnn_block):
        for row in block["per_class"]:
            per_class_rows.append({"model": block["model"], **row})
    pd.DataFrame(per_class_rows).to_csv(METRICS_DIR / "per_class_test.csv", index=False, float_format="%.4f")

    # 保存预测，供错误分析使用（测试集只在本脚本推理一次，错误分析读取缓存结果）
    np.savez(
        METRICS_DIR / "test_predictions.npz",
        y_true=y_true,
        svm_pred=svm_pred,
        cnn_pred=cnn_pred,
        svm_proba=svm_proba,
        cnn_proba=cnn_proba,
        rel_path=np.array(test["table"]["rel_path"].tolist()),
        speaker=np.array(test["table"]["speaker"].tolist()),
    )

    payload = {
        "model_sha256": {name: hashlib.sha256((MODELS_DIR / name).read_bytes()).hexdigest() for name in ("svm_best.joblib", "cnn_best.pt")},
        "n_test": int(len(y_true)),
        "note": "测试集仅在本脚本中评估一次，结果写入 results/metrics/；未用于调参。",
        "svm": svm_block,
        "cnn": cnn_block,
    }
    save_json(METRICS_DIR / "test_metrics.json", payload)

    _plot_confusion(np.array(svm_block["confusion"]), "SVM 测试集混淆矩阵（计数）", FIGURES_DIR / "svm_confusion_counts.png", False)
    _plot_confusion(np.array(svm_block["confusion"]), "SVM 测试集混淆矩阵（按行归一化）", FIGURES_DIR / "svm_confusion_norm.png", True)
    _plot_confusion(np.array(cnn_block["confusion"]), "小型 CNN 测试集混淆矩阵（计数）", FIGURES_DIR / "cnn_confusion_counts.png", False)
    _plot_confusion(np.array(cnn_block["confusion"]), "小型 CNN 测试集混淆矩阵（按行归一化）", FIGURES_DIR / "cnn_confusion_norm.png", True)
    _plot_training_curves()

    # 逐类 F1 对照柱状图
    fig, ax = plt.subplots(figsize=(9, 4.2), constrained_layout=True)
    x = np.arange(len(COMMANDS))
    w = 0.38
    svm_f1 = [row["f1"] for row in svm_block["per_class"]]
    cnn_f1 = [row["f1"] for row in cnn_block["per_class"]]
    ax.bar(x - w / 2, svm_f1, width=w, label="SVM", color="#1f4e79")
    ax.bar(x + w / 2, cnn_f1, width=w, label="SmallCNN", color="#c45911")
    ax.set_xticks(x)
    ax.set_xticklabels(COMMANDS)
    ax.set_ylabel("F1")
    ax.set_ylim(0, 1.05)
    ax.set_title("测试集逐类 F1：SVM vs 小型 CNN")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.savefig(FIGURES_DIR / "per_class_f1_compare.png")
    plt.close(fig)

    print("测试集评估（仅此一次）：")
    print(compare.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n指标与图表已写入 {METRICS_DIR} 与 {FIGURES_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
