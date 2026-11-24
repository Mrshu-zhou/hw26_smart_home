"""训练小型 CNN：对数 Mel 谱输入，验证集早停，训练过程可断点续训。不接触测试集。"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.config import (
    CNN_BATCH_SIZE,
    CNN_DROPOUT,
    CNN_EPOCHS,
    CNN_LR,
    CNN_MAX_SHIFT_FRAMES,
    CNN_PATIENCE,
    CNN_WEIGHT_DECAY,
    COMMANDS,
    MODELS_DIR,
    NUM_CLASSES,
    SEED,
)
from src.features import build_split_cache, caches_exist, load_caches
from src.utils import ensure_dirs, save_json, set_seed


class LogMelDataset(Dataset):
    def __init__(self, logmel: np.ndarray, y: np.ndarray, augment: bool = False):
        self.logmel = logmel
        self.y = y
        self.augment = augment

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, idx: int):
        x = self.logmel[idx]
        if self.augment and CNN_MAX_SHIFT_FRAMES > 0:
            shift = int(np.random.randint(-CNN_MAX_SHIFT_FRAMES, CNN_MAX_SHIFT_FRAMES + 1))
            if shift != 0:
                x = np.roll(x, shift, axis=1)
        tensor = torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0)  # (1, n_mels, T)
        label = torch.tensor(int(self.y[idx]), dtype=torch.long)
        return tensor, label


class SmallCNN(nn.Module):
    """三层卷积 + 全局平均池化 + 一层全连接，参数量小，CPU 也可训练。"""

    def __init__(self, n_classes: int = NUM_CLASSES, dropout: float = CNN_DROPOUT):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _run_epoch(model, loader, criterion, optimizer, device, train: bool) -> tuple[float, float]:
    if train:
        model.train()
    else:
        model.eval()
    total_loss = 0.0
    total_correct = 0
    total = 0
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=False)
            yb = yb.to(device, non_blocking=False)
            if train:
                optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            if train:
                loss.backward()
                optimizer.step()
            total_loss += float(loss.item()) * yb.size(0)
            pred = logits.argmax(dim=1)
            total_correct += int((pred == yb).sum().item())
            total += int(yb.size(0))
    return total_loss / max(total, 1), total_correct / max(total, 1)


def main() -> int:
    parser = argparse.ArgumentParser(description="训练小型 CNN")
    parser.add_argument("--resume", action="store_true", help="从 last.pt 继续训练")
    parser.add_argument("--epochs", type=int, default=CNN_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=CNN_BATCH_SIZE)
    args = parser.parse_args()

    if (MODELS_DIR.parent / "results" / "metrics" / "test_metrics.json").is_file():
        raise RuntimeError("本目录包含已冻结测试结果。为防止测试集调参，不覆盖已评估模型。请保留交付目录，在新的空输出目录中按预定协议从头复现。")
    set_seed()
    ensure_dirs()
    for split in ("train", "val"):
        if not caches_exist(split):
            build_split_cache(split)

    train = load_caches("train")
    val = load_caches("val")
    device = _device()
    print(f"设备: {device}  训练 {len(train['y'])}  验证 {len(val['y'])}")

    num_workers = 0  # 跨平台稳定，避免 Windows 多进程问题
    train_loader = DataLoader(
        LogMelDataset(train["logmel"], train["y"], augment=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=False,
    )
    val_loader = DataLoader(
        LogMelDataset(val["logmel"], val["y"], augment=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    model = SmallCNN().to(device)
    print(f"可训练参数量: {count_parameters(model)}")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=CNN_LR, weight_decay=CNN_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    history = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}
    start_epoch = 1
    best_val_acc = -1.0
    best_state = None
    stale = 0

    last_path = MODELS_DIR / "cnn_last.pt"
    best_path = MODELS_DIR / "cnn_best.pt"
    if args.resume and last_path.is_file():
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        history = ckpt.get("history", history)
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_acc = float(ckpt.get("best_val_acc", -1.0))
        stale = int(ckpt.get("stale", 0))
        if best_path.is_file():
            best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
            best_state = best_ckpt["model"]
        if "rng_torch" in ckpt:
            torch.set_rng_state(ckpt["rng_torch"].cpu())
            np.random.set_state(ckpt["rng_numpy"])
            random.setstate(ckpt["rng_python"])
            if device.type == "cuda" and ckpt.get("rng_cuda") is not None:
                torch.cuda.set_rng_state_all(ckpt["rng_cuda"])
        print(f"已从 {last_path} 恢复，将从第 {start_epoch} 轮继续。")

    t_all = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = _run_epoch(model, train_loader, criterion, optimizer, device, True)
        val_loss, val_acc = _run_epoch(model, val_loader, criterion, None, device, False)
        scheduler.step(val_acc)
        lr = optimizer.param_groups[0]["lr"]
        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(lr)
        improved = val_acc > best_val_acc + 1e-6
        if improved:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
            torch.save(
                {
                    "model": best_state,
                    "val_acc": best_val_acc,
                    "epoch": epoch,
                    "commands": COMMANDS,
                    "seed": SEED,
                    "arch": "SmallCNN",
                },
                best_path,
            )
        else:
            stale += 1
        torch.save(
            {
                "model": model.state_dict(),
                "rng_torch": torch.get_rng_state(),
                "rng_numpy": np.random.get_state(),
                "rng_python": random.getstate(),
                "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "history": history,
                "epoch": epoch,
                "best_val_acc": best_val_acc,
                "stale": stale,
                "commands": COMMANDS,
                "seed": SEED,
            },
            last_path,
        )
        flag = "*" if improved else " "
        print(
            f"Epoch {epoch:02d}/{args.epochs} {flag}  "
            f"train loss={train_loss:.4f} acc={train_acc:.4f}  "
            f"val loss={val_loss:.4f} acc={val_acc:.4f}  "
            f"lr={lr:.2e}  {time.time() - t0:.1f}s"
        )
        if stale >= CNN_PATIENCE:
            print(f"验证集准确率连续 {CNN_PATIENCE} 轮未提升，提前停止。")
            break

    elapsed = time.time() - t_all
    # 导出纯 state_dict，便于演示加载
    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save(
        {
            "model": best_state,
            "val_acc": best_val_acc,
            "history": history,
            "commands": COMMANDS,
            "seed": SEED,
            "arch": "SmallCNN",
            "n_params": count_parameters(model),
        },
        MODELS_DIR / "cnn_best.pt",
    )
    log = {
        "seed": SEED,
        "device": str(device),
        "n_params": count_parameters(model),
        "batch_size": args.batch_size,
        "epochs_requested": args.epochs,
        "epochs_ran": history["epoch"][-1] if history["epoch"] else 0,
        "lr": CNN_LR,
        "weight_decay": CNN_WEIGHT_DECAY,
        "dropout": CNN_DROPOUT,
        "augment": f"time_shift_frames<=±{CNN_MAX_SHIFT_FRAMES}",
        "best_val_acc": float(best_val_acc),
        "history": history,
        "train_seconds": elapsed,
        "note": "早停与学习率调整仅依据验证集；测试集未参与训练、调参或模型选择。",
    }
    save_json(MODELS_DIR / "cnn_train_log.json", log)
    print(f"最佳验证准确率 {best_val_acc:.4f}，模型已保存到 {MODELS_DIR / 'cnn_best.pt'}（总耗时 {elapsed:.1f}s）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
