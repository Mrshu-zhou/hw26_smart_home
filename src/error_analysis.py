"""基于已保存的测试集预测做错误分析，不再对测试集重新推理调参。"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.audio import load_waveform
from src.config import COMMANDS, ERRORS_DIR, FIGURES_DIR, HOP_LENGTH, ID_TO_LABEL, METRICS_DIR, RAW_DATA_DIR, SAMPLE_RATE
from src.utils import ensure_dirs, save_json, setup_matplotlib


def _require_predictions() -> dict:
    path = METRICS_DIR / "test_predictions.npz"
    if not path.is_file():
        raise FileNotFoundError(f"未找到 {path}，请先运行 python -m src.evaluate")
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def _pair_table(y_true, y_pred, model_name: str) -> pd.DataFrame:
    rows = []
    for t, p in zip(y_true, y_pred):
        if t != p:
            rows.append((ID_TO_LABEL[int(t)], ID_TO_LABEL[int(p)]))
    counter = Counter(rows)
    recs = [
        {"model": model_name, "true": a, "pred": b, "count": c}
        for (a, b), c in counter.most_common()
    ]
    return pd.DataFrame(recs)


def _plot_top_pairs(df: pd.DataFrame, title: str, path: Path, top_k: int = 10) -> None:
    if df.empty:
        return
    part = df.head(top_k).iloc[::-1]
    labels = [f"{t}→{p}" for t, p in zip(part["true"], part["pred"])]
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax.barh(labels, part["count"], color="#c45911")
    ax.set_xlabel("错误条数")
    ax.set_title(title)
    fig.savefig(path)
    plt.close(fig)


def _select_cases(y_true, y_pred, proba, rel_path, speaker, max_cases: int = 12) -> list[dict]:
    """选取若干典型错误：优先覆盖高频混淆对，并包含低置信与高置信误判。"""
    errors = []
    for i, (t, p) in enumerate(zip(y_true, y_pred)):
        if t == p:
            continue
        conf = float(proba[i, int(p)])
        errors.append(
            {
                "index": int(i),
                "rel_path": str(rel_path[i]),
                "speaker": str(speaker[i]),
                "true": ID_TO_LABEL[int(t)],
                "pred": ID_TO_LABEL[int(p)],
                "confidence": conf,
                "true_prob": float(proba[i, int(t)]),
            }
        )
    if not errors:
        return []

    selected: list[dict] = []
    used = set()
    pair_buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for item in errors:
        pair_buckets[(item["true"], item["pred"])].append(item)

    # 每个高频混淆对取置信度最高与最低各一条
    ranked_pairs = sorted(pair_buckets.items(), key=lambda kv: len(kv[1]), reverse=True)
    for (_pair, items) in ranked_pairs:
        items_sorted = sorted(items, key=lambda x: x["confidence"])
        for cand in (items_sorted[0], items_sorted[-1]):
            if cand["index"] not in used:
                selected.append(cand)
                used.add(cand["index"])
            if len(selected) >= max_cases:
                return selected

    # 不足则按置信度补齐
    for item in sorted(errors, key=lambda x: x["confidence"]):
        if item["index"] not in used:
            selected.append(item)
            used.add(item["index"])
        if len(selected) >= max_cases:
            break
    return selected


def _plot_case(case: dict, out_path: Path) -> None:
    y = load_waveform(RAW_DATA_DIR / case["rel_path"])
    times = np.arange(len(y)) / SAMPLE_RATE
    mel = librosa.feature.melspectrogram(
        y=y, sr=SAMPLE_RATE, n_fft=400, hop_length=HOP_LENGTH, n_mels=40, fmin=20, fmax=8000
    )
    logmel = librosa.power_to_db(mel, ref=np.max)
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.2), constrained_layout=True)
    axes[0].plot(times, y, color="#1f4e79", linewidth=0.8)
    axes[0].set_xlim(0, 1.0)
    axes[0].set_xlabel("时间 / s")
    axes[0].set_ylabel("幅度")
    axes[0].set_title(
        f"{case['rel_path']}  真实={case['true']}  预测={case['pred']}  "
        f"预测置信度={case['confidence']:.2f}  真实类概率={case['true_prob']:.2f}"
    )
    img = librosa.display.specshow(
        logmel, sr=SAMPLE_RATE, hop_length=HOP_LENGTH, x_axis="time", y_axis="mel", ax=axes[1], cmap="magma"
    )
    axes[1].set_xlabel("时间 / s")
    axes[1].set_ylabel("Mel")
    fig.colorbar(img, ax=axes[1], format="%+2.0f dB")
    fig.savefig(out_path)
    plt.close(fig)


def _comment_for(case: dict) -> str:
    pair = (case["true"], case["pred"])
    comments = {
        ("go", "no"): "go 与 no 同为后元音、辅音时长较短，低能量或截幅时易混。",
        ("no", "go"): "no 与 go 的摩擦/爆破段不明显时，谱形接近。",
        ("on", "off"): "on/off 共享元音，差别主要在词尾摩擦，弱辅音或噪声下易混。",
        ("off", "on"): "off 词尾 /f/ 若被截断或能量偏低，容易被判成 on。",
        ("up", "off"): "up 与 off 都有后元音色彩，短时谱高峰位置可能接近。",
        ("left", "yes"): "部分说话人的 /ɛ/ 与 yes 的起始段可能在 Mel 谱上相近。",
        ("right", "yes"): "right 的卷舌起始较弱时，残留谱可能接近其他长元音指令。",
        ("stop", "off"): "词尾清辅音减弱时，stop 的后半段与 off 容易混淆。",
        ("down", "no"): "down 与 no 都含鼻音/后元音，发音含糊时谱峰接近。",
        ("left", "off"): "词尾辅音不清时，left 后半段可能被看成 off。",
    }
    if pair in comments:
        return comments[pair]
    if case["confidence"] >= 0.85 and case["true_prob"] < 0.15:
        return "模型以较高置信度判错，可能是口音、截幅或指令本身发音接近导致的系统性混淆。"
    if case["confidence"] < 0.4:
        return "最高类概率偏低，属于边界样本，波形可能过短、过弱或含较多噪声。"
    return "该样本在时频结构上与预测类有相似之处，或存在截断、低音量、背景噪声等异常。"


def main() -> int:
    setup_matplotlib()
    ensure_dirs()
    ERRORS_DIR.mkdir(parents=True, exist_ok=True)
    pred = _require_predictions()
    y_true = pred["y_true"]
    rel_path = pred["rel_path"]
    speaker = pred["speaker"]

    summaries = {}
    all_case_rows = []
    for model_name, y_pred, proba in (
        ("SVM", pred["svm_pred"], pred["svm_proba"]),
        ("SmallCNN", pred["cnn_pred"], pred["cnn_proba"]),
    ):
        n_err = int((y_true != y_pred).sum())
        n = int(len(y_true))
        pairs = _pair_table(y_true, y_pred, model_name)
        pairs.to_csv(ERRORS_DIR / f"{model_name.lower()}_confusion_pairs.csv", index=False)
        _plot_top_pairs(
            pairs,
            f"{model_name} 测试集最高频混淆对",
            FIGURES_DIR / f"{model_name.lower()}_top_confusions.png",
        )
        cases = _select_cases(y_true, y_pred, proba, rel_path, speaker, max_cases=12)
        case_dir = ERRORS_DIR / model_name.lower()
        case_dir.mkdir(parents=True, exist_ok=True)
        case_docs = []
        for k, case in enumerate(cases, start=1):
            case = dict(case)
            case["comment"] = _comment_for(case)
            img_name = f"{k:02d}_{case['true']}_as_{case['pred']}.png"
            _plot_case(case, case_dir / img_name)
            case["figure"] = str(Path("results/errors") / model_name.lower() / img_name)
            case_docs.append(case)
            all_case_rows.append({"model": model_name, **{k2: case[k2] for k2 in ("rel_path", "speaker", "true", "pred", "confidence", "true_prob", "comment", "figure")}})

        summaries[model_name] = {
            "n_test": n,
            "n_errors": n_err,
            "error_rate": n_err / n if n else 0.0,
            "top_pairs": pairs.head(10).to_dict(orient="records") if not pairs.empty else [],
            "cases": case_docs,
        }
        print(f"{model_name}: 测试 {n} 条，错误 {n_err} 条（{n_err / n:.2%}）")
        if not pairs.empty:
            print(pairs.head(8).to_string(index=False))

    pd.DataFrame(all_case_rows).to_csv(ERRORS_DIR / "selected_cases.csv", index=False, float_format="%.4f")
    save_json(ERRORS_DIR / "error_analysis.json", summaries)
    print(f"错误分析已写入 {ERRORS_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
