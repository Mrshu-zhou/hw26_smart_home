"""音频读取与预处理：重采样、预加重、定长填充/截断。"""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from src.config import (
    FMAX,
    FMIN,
    HOP_LENGTH,
    N_FFT,
    N_FRAMES,
    N_MELS,
    N_MFCC,
    N_SAMPLES,
    PREEMPHASIS,
    SAMPLE_RATE,
    WIN_LENGTH,
)


def load_waveform(
    path: str | Path,
    sr: int = SAMPLE_RATE,
    n_samples: int = N_SAMPLES,
    preemphasis: float = PREEMPHASIS,
) -> np.ndarray:
    """读取单条 wav，转为单声道、定点采样率、固定长度的 float32 波形。"""
    y, file_sr = sf.read(str(path), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = np.mean(y, axis=1).astype(np.float32)
    if file_sr != sr:
        y = librosa.resample(y, orig_sr=file_sr, target_sr=sr).astype(np.float32)
    if preemphasis and preemphasis > 0:
        y = np.append(y[0], y[1:] - preemphasis * y[:-1]).astype(np.float32)
    if y.shape[0] < n_samples:
        y = np.pad(y, (0, n_samples - y.shape[0]))
    elif y.shape[0] > n_samples:
        y = y[:n_samples]
    return y.astype(np.float32, copy=False)


def mfcc_sequence(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (mfcc, delta, delta-delta)，形状均为 (n_mfcc, T)。"""
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        center=True,
    )
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)
    return mfcc, delta, delta2


def mfcc_stat_vector(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """SVM 用的固定长度特征：MFCC/Δ/ΔΔ 的均值、标准差、最大值、中位数。"""
    parts: list[np.ndarray] = []
    for feat in mfcc_sequence(y, sr=sr):
        parts.extend(
            [
                feat.mean(axis=1),
                feat.std(axis=1),
                feat.max(axis=1),
                np.median(feat, axis=1),
            ]
        )
    return np.concatenate(parts, axis=0).astype(np.float32)


def logmel_spectrogram(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """CNN 输入：对数 Mel 谱，按句做零均值单位方差归一化，形状 (n_mels, N_FRAMES)。"""
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        center=True,
        power=2.0,
    )
    logmel = librosa.power_to_db(mel, ref=np.max)
    logmel = _fix_frames(logmel, N_FRAMES)
    mean = logmel.mean()
    std = logmel.std()
    logmel = (logmel - mean) / (std + 1e-6)
    return logmel.astype(np.float32)


def stft_spectrogram(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """幅度谱（dB），用于时频分析可视化。"""
    spec = np.abs(
        librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH, center=True)
    )
    return librosa.amplitude_to_db(spec, ref=np.max)


def _fix_frames(arr: np.ndarray, n_frames: int) -> np.ndarray:
    t = arr.shape[1]
    if t < n_frames:
        arr = np.pad(arr, ((0, 0), (0, n_frames - t)))
    elif t > n_frames:
        arr = arr[:, :n_frames]
    return arr
