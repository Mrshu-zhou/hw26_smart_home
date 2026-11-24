"""通用工具：随机种子、目录、matplotlib 中文字体、JSON/CSV 读写。"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np

from src.config import (
    CACHE_DIR,
    ERRORS_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    SEED,
    SPLITS_DIR,
    TIMEFREQ_DIR,
)


def set_seed(seed: int = SEED) -> None:
    """固定 Python / NumPy / PyTorch 随机种子，便于复现。"""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def ensure_dirs() -> None:
    for path in (
        SPLITS_DIR,
        CACHE_DIR,
        MODELS_DIR,
        RESULTS_DIR,
        FIGURES_DIR,
        METRICS_DIR,
        ERRORS_DIR,
        TIMEFREQ_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def setup_matplotlib() -> None:
    """优先使用 Noto / 微软雅黑等中文字体，避免图中汉字缺字。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "Microsoft YaHei",
        "SimHei",
        "PingFang SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 150
    plt.rcParams["savefig.bbox"] = "tight"


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_speaker_id(filename: str) -> str:
    """从 Speech Commands 文件名解析说话人 ID。

    标准命名：``<speaker_id>_nohash_<utt_index>.wav``。
    """
    stem = Path(filename).stem
    marker = "_nohash_"
    if marker in stem:
        return stem.split(marker)[0]
    return stem.split("_")[0]
