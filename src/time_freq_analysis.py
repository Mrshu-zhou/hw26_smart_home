"""时频分析可视化：波形、幅度谱、Mel 谱、MFCC，以及易混指令对比。"""

from __future__ import annotations

import sys

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

from src.audio import load_waveform, mfcc_sequence, stft_spectrogram
from src.config import COMMANDS, HOP_LENGTH, RAW_DATA_DIR, SAMPLE_RATE, TIMEFREQ_DIR
from src.features import load_split_table
from src.utils import ensure_dirs, set_seed, setup_matplotlib


def _pick_examples() -> dict[str, str]:
    """从训练集为每个类别固定挑选一条样本（按路径排序后取第 0 条）。"""
    df = load_split_table("train")
    picked: dict[str, str] = {}
    for label in COMMANDS:
        part = df[df["label"] == label].sort_values("rel_path")
        if part.empty:
            raise RuntimeError(f"训练集中没有类别 {label}")
        picked[label] = part.iloc[0]["rel_path"]
    return picked


def _plot_one(rel_path: str, out_path) -> None:
    y = load_waveform(RAW_DATA_DIR / rel_path)
    times = np.arange(len(y)) / SAMPLE_RATE
    spec = stft_spectrogram(y)
    mel = librosa.feature.melspectrogram(
        y=y, sr=SAMPLE_RATE, n_fft=400, hop_length=HOP_LENGTH, n_mels=40, fmin=20, fmax=8000
    )
    logmel = librosa.power_to_db(mel, ref=np.max)
    mfcc, _, _ = mfcc_sequence(y)

    fig, axes = plt.subplots(4, 1, figsize=(8, 10), constrained_layout=True)
    axes[0].plot(times, y, color="#1f4e79", linewidth=0.8)
    axes[0].set_title(f"波形  {rel_path}")
    axes[0].set_xlabel("时间 / s")
    axes[0].set_ylabel("幅度")
    axes[0].set_xlim(0, 1.0)

    img1 = librosa.display.specshow(
        spec, sr=SAMPLE_RATE, hop_length=HOP_LENGTH, x_axis="time", y_axis="hz", ax=axes[1], cmap="magma"
    )
    axes[1].set_title("短时傅里叶变换幅度谱")
    axes[1].set_xlabel("时间 / s")
    axes[1].set_ylabel("频率 / Hz")
    fig.colorbar(img1, ax=axes[1], format="%+2.0f dB")

    img2 = librosa.display.specshow(
        logmel, sr=SAMPLE_RATE, hop_length=HOP_LENGTH, x_axis="time", y_axis="mel", fmin=20, fmax=8000, ax=axes[2], cmap="magma"
    )
    axes[2].set_title("对数 Mel 频谱")
    axes[2].set_xlabel("时间 / s")
    axes[2].set_ylabel("Mel")
    fig.colorbar(img2, ax=axes[2], format="%+2.0f dB")

    img3 = librosa.display.specshow(
        mfcc, sr=SAMPLE_RATE, hop_length=HOP_LENGTH, x_axis="time", ax=axes[3], cmap="coolwarm"
    )
    axes[3].set_title("MFCC")
    axes[3].set_xlabel("时间 / s")
    axes[3].set_ylabel("倒谱系数")
    fig.colorbar(img3, ax=axes[3])

    fig.savefig(out_path)
    plt.close(fig)


def _plot_grid(picked: dict[str, str], out_path) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(16, 6.2), constrained_layout=True)
    for ax, label in zip(axes.ravel(), COMMANDS):
        y = load_waveform(RAW_DATA_DIR / picked[label])
        mel = librosa.feature.melspectrogram(
            y=y, sr=SAMPLE_RATE, n_fft=400, hop_length=HOP_LENGTH, n_mels=40, fmin=20, fmax=8000
        )
        logmel = librosa.power_to_db(mel, ref=np.max)
        img = librosa.display.specshow(
            logmel, sr=SAMPLE_RATE, hop_length=HOP_LENGTH, x_axis="time", y_axis="mel", ax=ax, cmap="magma"
        )
        ax.set_title(label)
        ax.set_xlabel("时间 / s")
        ax.set_ylabel("Mel")
    fig.colorbar(img, ax=axes.ravel().tolist(), format="%+2.0f dB", shrink=0.8)
    fig.suptitle("十类智能家居指令的对数 Mel 频谱示例（训练集）", fontsize=13)
    fig.savefig(out_path)
    plt.close(fig)


def _plot_waveform_grid(picked: dict[str, str], out_path) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(16, 5.4), constrained_layout=True)
    for ax, label in zip(axes.ravel(), COMMANDS):
        y = load_waveform(RAW_DATA_DIR / picked[label])
        times = np.arange(len(y)) / SAMPLE_RATE
        ax.plot(times, y, color="#1f4e79", linewidth=0.7)
        ax.set_title(label)
        ax.set_xlim(0, 1.0)
        ax.set_xlabel("时间 / s")
        ax.set_ylabel("幅度")
    fig.suptitle("十类智能家居指令的波形示例（训练集）", fontsize=13)
    fig.savefig(out_path)
    plt.close(fig)


def _plot_confusable_pairs(picked: dict[str, str], out_path) -> None:
    pairs = [("on", "off"), ("yes", "no"), ("go", "stop"), ("left", "right"), ("up", "down")]
    fig, axes = plt.subplots(len(pairs), 2, figsize=(8, 11), constrained_layout=True)
    for row, (a, b) in enumerate(pairs):
        for col, label in enumerate((a, b)):
            y = load_waveform(RAW_DATA_DIR / picked[label])
            mel = librosa.feature.melspectrogram(
                y=y, sr=SAMPLE_RATE, n_fft=400, hop_length=HOP_LENGTH, n_mels=40, fmin=20, fmax=8000
            )
            logmel = librosa.power_to_db(mel, ref=np.max)
            ax = axes[row, col]
            librosa.display.specshow(
                logmel, sr=SAMPLE_RATE, hop_length=HOP_LENGTH, x_axis="time", y_axis="mel", ax=ax, cmap="magma"
            )
            ax.set_title(label)
            ax.set_xlabel("时间 / s")
            ax.set_ylabel("Mel")
    fig.suptitle("易混指令对的对数 Mel 频谱对比", fontsize=13)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> int:
    set_seed()
    setup_matplotlib()
    ensure_dirs()
    TIMEFREQ_DIR.mkdir(parents=True, exist_ok=True)
    picked = _pick_examples()
    (TIMEFREQ_DIR / "example_paths.txt").write_text(
        "\n".join(f"{k}\t{v}" for k, v in picked.items()) + "\n", encoding="utf-8"
    )
    _plot_waveform_grid(picked, TIMEFREQ_DIR / "waveforms_grid.png")
    _plot_grid(picked, TIMEFREQ_DIR / "logmel_grid.png")
    _plot_confusable_pairs(picked, TIMEFREQ_DIR / "confusable_pairs.png")
    detail_dir = TIMEFREQ_DIR / "per_class"
    detail_dir.mkdir(parents=True, exist_ok=True)
    for label, rel in picked.items():
        _plot_one(rel, detail_dir / f"{label}.png")
    print(f"时频分析图已保存到 {TIMEFREQ_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
