"""批量提取并缓存 SVM 统计特征与 CNN 用对数 Mel 谱。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

from src.audio import load_waveform, logmel_spectrogram, mfcc_stat_vector
from src.config import CACHE_DIR, COMMANDS, N_FRAMES, N_MELS, RAW_DATA_DIR, SPLITS_DIR
from src.utils import ensure_dirs, save_json


def load_split_table(split: str) -> pd.DataFrame:
    path = SPLITS_DIR / f"{split}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"未找到划分文件 {path}，请先运行 python -m src.prepare_splits")
    return pd.read_csv(path)


def _extract_one(rel_path: str) -> tuple[np.ndarray, np.ndarray]:
    wav = load_waveform(RAW_DATA_DIR / rel_path)
    svm_vec = mfcc_stat_vector(wav)
    logmel = logmel_spectrogram(wav)
    return svm_vec, logmel


def cache_paths(split: str) -> dict[str, Path]:
    return {
        "svm": CACHE_DIR / f"svm_{split}.npy",
        "logmel": CACHE_DIR / f"logmel_{split}.npy",
        "y": CACHE_DIR / f"y_{split}.npy",
        "meta": CACHE_DIR / f"meta_{split}.npz",
    }


def caches_exist(split: str) -> bool:
    paths = cache_paths(split)
    return all(paths[k].is_file() for k in ("svm", "logmel", "y"))


def load_caches(split: str) -> dict[str, np.ndarray | pd.DataFrame]:
    paths = cache_paths(split)
    df = load_split_table(split)
    return {
        "svm": np.load(paths["svm"]),
        "logmel": np.load(paths["logmel"]),
        "y": np.load(paths["y"]),
        "table": df,
    }


def build_split_cache(split: str, n_jobs: int = -1, overwrite: bool = False) -> None:
    ensure_dirs()
    paths = cache_paths(split)
    if caches_exist(split) and not overwrite:
        print(f"{split} 特征缓存已存在，跳过。")
        return

    df = load_split_table(split)
    rels = df["rel_path"].tolist()
    print(f"正在提取 {split} 特征（{len(rels)} 条）…")
    results = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(_extract_one)(rel) for rel in tqdm(rels, desc=f"features[{split}]", mininterval=1.0)
    )
    svm_feats = np.stack([item[0] for item in results], axis=0)
    logmels = np.stack([item[1] for item in results], axis=0)
    y = df["label_id"].to_numpy(dtype=np.int64)

    if logmels.shape[1:] != (N_MELS, N_FRAMES):
        raise RuntimeError(f"{split} log-Mel 形状异常: {logmels.shape}，期望 (*, {N_MELS}, {N_FRAMES})")

    np.save(paths["svm"], svm_feats)
    np.save(paths["logmel"], logmels)
    np.save(paths["y"], y)
    save_json(
        CACHE_DIR / f"cache_info_{split}.json",
        {
            "n": int(len(df)),
            "svm_shape": list(svm_feats.shape),
            "logmel_shape": list(logmels.shape),
            "labels": COMMANDS,
        },
    )
    print(f"  SVM 特征 {svm_feats.shape} -> {paths['svm']}")
    print(f"  log-Mel {logmels.shape} -> {paths['logmel']}")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="提取并缓存特征")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()
    for split in ("train", "val", "test"):
        build_split_cache(split, n_jobs=args.n_jobs, overwrite=args.overwrite)
    return 0


if __name__ == "__main__":
    sys.exit(main())
