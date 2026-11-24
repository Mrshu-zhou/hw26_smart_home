"""一键复现：下载数据、划分、时频分析、提特征、训练、评估与错误分析。"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_step(title: str, args: list[str]) -> None:
    print("\n" + "=" * 72)
    print(title)
    print(" ".join(args))
    print("=" * 72, flush=True)
    completed = subprocess.run(args, cwd=str(ROOT), check=False)
    if completed.returncode != 0:
        raise SystemExit(f"步骤失败：{title}（退出码 {completed.returncode}）")


def main() -> int:
    parser = argparse.ArgumentParser(description="一键复现第 26 题实验")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-train", action="store_true", help="跳过训练，仅做划分/特征/分析（需已有模型）")
    parser.add_argument("--resume-cnn", action="store_true")
    args = parser.parse_args()
    if (ROOT / "results/metrics/test_metrics.json").is_file():
        print("该目录已经完成一次性独立测试。已交付模型和指标保持冻结，不重新训练或测试。")
        print("演示：python app/demo.py；从头复现：复制代码到新的空目录（不含 models/results/data/cache），再运行本脚本。")
        return 0
    py = sys.executable

    if not args.skip_download:
        run_step("1. 下载并解压数据", [py, "-m", "src.download_data"])
    else:
        print("已跳过下载。")

    run_step("2. 官方列表划分 + 说话人泄漏检查", [py, "-m", "src.prepare_splits"])
    run_step("数据质量核对", [py, "-m", "src.audit_data"])
    run_step("3. 时频分析出图", [py, "-m", "src.time_freq_analysis"])
    run_step("4. 提取并缓存特征", [py, "-m", "src.features"])
    run_step("训练集特征可视化", [py, "-m", "src.feature_viz"])

    if not args.skip_train:
        run_step("5. 训练 SVM（仅用训练/验证集调参）", [py, "-m", "src.train_svm"])
        cnn_cmd = [py, "-m", "src.train_cnn"]
        if args.resume_cnn:
            cnn_cmd.append("--resume")
        run_step("6. 训练小型 CNN（验证集早停，可断点续训）", cnn_cmd)
    else:
        print("已跳过训练。")

    run_step("7. 独立测试集评估（仅一次）", [py, "-m", "src.evaluate"])
    run_step("8. 错误案例分析", [py, "-m", "src.error_analysis"])
    print("\n全部步骤完成。启动演示：")
    print(f"  {py} app/demo.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
