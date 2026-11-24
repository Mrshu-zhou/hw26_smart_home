"""全局配置：路径、随机种子、特征与模型超参数。"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# 复现
# ---------------------------------------------------------------------------
SEED = 42

# ---------------------------------------------------------------------------
# 任务与数据
# ---------------------------------------------------------------------------
COMMANDS = [
    "on",
    "off",
    "yes",
    "no",
    "up",
    "down",
    "stop",
    "go",
    "left",
    "right",
]
LABEL_TO_ID = {name: idx for idx, name in enumerate(COMMANDS)}
ID_TO_LABEL = {idx: name for name, idx in LABEL_TO_ID.items()}
NUM_CLASSES = len(COMMANDS)

SAMPLE_RATE = 16000
AUDIO_SECONDS = 1.0
N_SAMPLES = int(SAMPLE_RATE * AUDIO_SECONDS)

# 预加重系数；设为 0 则关闭
PREEMPHASIS = 0.97

# STFT / Mel / MFCC（25 ms 窗，10 ms 帧移）
N_FFT = 400
HOP_LENGTH = 160
WIN_LENGTH = 400
N_MELS = 40
N_MFCC = 20
FMIN = 20.0
FMAX = 8000.0
# 1 s、center=True 时帧数约为 101
N_FRAMES = 1 + N_SAMPLES // HOP_LENGTH

# ---------------------------------------------------------------------------
# 路径（均位于本项目目录内，不写入课程文件夹根目录）
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "speech_commands_v0.02"
SPLITS_DIR = DATA_DIR / "splits"
CACHE_DIR = DATA_DIR / "cache"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"
ERRORS_DIR = RESULTS_DIR / "errors"
TIMEFREQ_DIR = RESULTS_DIR / "timefreq"
REPORTS_DIR = PROJECT_ROOT / "reports"

DATASET_URLS = [
    "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz",
    "https://download.tensorflow.org/data/speech_commands_v0.02.tar.gz",
]
ARCHIVE_NAME = "speech_commands_v0.02.tar.gz"
# 官方 v0.02 压缩包 SHA-256，下载后用于校验
ARCHIVE_SHA256 = "af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58"
SELECTIVE_EXTRACT = [
    "on",
    "off",
    "yes",
    "no",
    "up",
    "down",
    "stop",
    "go",
    "left",
    "right",
    "validation_list.txt",
    "testing_list.txt",
    "LICENSE",
    "README.md",
]

# ---------------------------------------------------------------------------
# SVM
# ---------------------------------------------------------------------------
# 对 MFCC / Δ / ΔΔ 各统计 mean、std、max、median，维度 = 20 * 4 * 3 = 240
SVM_C_GRID = [0.1, 1.0, 10.0]
SVM_RBF_C_GRID = [1.0, 10.0]
SVM_MAX_ITER = 8000

# ---------------------------------------------------------------------------
# 小型 CNN
# ---------------------------------------------------------------------------
CNN_BATCH_SIZE = 64
CNN_EPOCHS = 25
CNN_LR = 1e-3
CNN_WEIGHT_DECAY = 1e-4
CNN_DROPOUT = 0.3
CNN_PATIENCE = 6
CNN_MAX_SHIFT_FRAMES = 8  # 训练时频谱时间平移增强，约 80 ms
