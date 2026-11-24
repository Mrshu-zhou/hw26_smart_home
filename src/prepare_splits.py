"""按官方 validation/testing 列表划分，并核对无说话人泄漏。"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from src.config import COMMANDS, LABEL_TO_ID, RAW_DATA_DIR, SPLITS_DIR
from src.download_data import dataset_is_ready
from src.utils import ensure_dirs, parse_speaker_id, save_json


def _normalize_rel(path_str: str) -> str:
    return path_str.strip().replace("\\", "/").lstrip("./")


def _load_official_list(path: Path) -> set[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return {_normalize_rel(line) for line in lines if line.strip()}


def _collect_rows() -> pd.DataFrame:
    if not dataset_is_ready():
        raise FileNotFoundError(
            f"未找到数据集，请先运行 python -m src.download_data（目录: {RAW_DATA_DIR}）"
        )

    val_list = _load_official_list(RAW_DATA_DIR / "validation_list.txt")
    test_list = _load_official_list(RAW_DATA_DIR / "testing_list.txt")
    overlap = val_list & test_list
    if overlap:
        raise RuntimeError(f"官方验证集与测试集存在 {len(overlap)} 条重复路径，例如 {next(iter(overlap))}")

    rows: list[dict] = []
    for label in COMMANDS:
        folder = RAW_DATA_DIR / label
        for wav in sorted(folder.glob("*.wav")):
            rel = f"{label}/{wav.name}"
            if rel in test_list:
                split = "test"
            elif rel in val_list:
                split = "val"
            else:
                split = "train"
            rows.append(
                {
                    "rel_path": rel,
                    "label": label,
                    "label_id": LABEL_TO_ID[label],
                    "speaker": parse_speaker_id(wav.name),
                    "split": split,
                    "filename": wav.name,
                }
            )
    return pd.DataFrame(rows)


def _speaker_leak_report(df: pd.DataFrame) -> dict:
    by_split = {
        split: set(group["speaker"].unique())
        for split, group in df.groupby("split")
    }
    leaks = {
        "train_val": sorted(by_split.get("train", set()) & by_split.get("val", set())),
        "train_test": sorted(by_split.get("train", set()) & by_split.get("test", set())),
        "val_test": sorted(by_split.get("val", set()) & by_split.get("test", set())),
    }
    leaked_speakers = sorted(set(leaks["train_val"] + leaks["train_test"] + leaks["val_test"]))
    return {
        "n_speakers_train": len(by_split.get("train", set())),
        "n_speakers_val": len(by_split.get("val", set())),
        "n_speakers_test": len(by_split.get("test", set())),
        "leaks": leaks,
        "n_leaked_speakers": len(leaked_speakers),
        "leaked_speakers": leaked_speakers,
        "passed": len(leaked_speakers) == 0,
    }


def _fix_speaker_leaks(df: pd.DataFrame, report: dict) -> pd.DataFrame:
    """若发现泄漏，将同一说话人全部并入其当前样本数最多的集合（测试集优先不被污染：
    若该说话人已出现在 test，则其所有样本进入 test；否则进入样本最多的非 test 集合）。

    官方划分通常已无泄漏，此函数仅作兜底，保证训练/验证/测试按说话人分组。
    """
    if report["passed"]:
        return df
    print("警告：检测到说话人泄漏，将按说话人整体重分配。")
    df = df.copy()
    for speaker in report["leaked_speakers"]:
        mask = df["speaker"] == speaker
        counts = df.loc[mask, "split"].value_counts().to_dict()
        if counts.get("test", 0) > 0:
            target = "test"
        else:
            # 在 train/val 中取样本数更多者；并列时留在 val
            target = "train" if counts.get("train", 0) > counts.get("val", 0) else "val"
        df.loc[mask, "split"] = target
        print(f"  说话人 {speaker}: {counts} -> {target}")
    return df


def main() -> int:
    ensure_dirs()
    df = _collect_rows()
    report = _speaker_leak_report(df)
    df = _fix_speaker_leaks(df, report)
    report_after = _speaker_leak_report(df)
    if not report_after["passed"]:
        raise RuntimeError("说话人泄漏修复失败，请检查划分逻辑。")

    for split in ("train", "val", "test"):
        part = df[df["split"] == split].sort_values(["label", "rel_path"])
        out = SPLITS_DIR / f"{split}.csv"
        part.to_csv(out, index=False)
        print(f"{split:5s}: {len(part):6d} 条, {part['speaker'].nunique():5d} 位说话人 -> {out}")

    counts = (
        df.pivot_table(index="label", columns="split", values="rel_path", aggfunc="count")
        .reindex(COMMANDS)[["train", "val", "test"]]
        .fillna(0)
        .astype(int)
    )
    counts["total"] = counts.sum(axis=1)
    counts.to_csv(SPLITS_DIR / "class_split_counts.csv")
    print("\n各类别样本数：")
    print(counts.to_string())

    payload = {
        "n_samples": int(len(df)),
        "counts": counts.to_dict(),
        "official_lists": {
            "validation_list": "data/speech_commands_v0.02/validation_list.txt",
            "testing_list": "data/speech_commands_v0.02/testing_list.txt",
        },
        "leak_check_before_fix": report,
        "leak_check_final": report_after,
        "rule": (
            "优先使用官方 validation_list.txt 与 testing_list.txt；"
            "未出现在两份列表中的样本归入训练集；"
            "按文件名中的说话人 ID 分组，同一说话人及其全部片段不得跨集合。"
        ),
    }
    save_json(SPLITS_DIR / "split_report.json", payload)
    print(f"\n说话人泄漏检查: 通过（泄漏说话人数 = {report_after['n_leaked_speakers']}）")
    print(f"划分报告已写入 {SPLITS_DIR / 'split_report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
