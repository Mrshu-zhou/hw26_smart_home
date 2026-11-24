"""智能家居语音指令识别演示：支持上传 wav 或麦克风录音。"""

from __future__ import annotations

import sys
import os
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr

from src.audio import load_waveform
from src.config import COMMANDS, PROJECT_ROOT
from src.predict import CNNPredictor, SVMPredictor


def _load_from_input(audio) -> np.ndarray:
    if audio is None:
        raise ValueError("请先录音或上传 wav 文件。")
    if isinstance(audio, (tuple, list)) and len(audio) == 2:
        # (sample_rate, ndarray)
        sr, data = audio
        tmp = PROJECT_ROOT / "data" / "cache" / "_demo_tmp.wav"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        import soundfile as sf

        data = np.asarray(data)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if data.dtype == np.int16:
            data = data.astype(np.float32) / 32768.0
        else:
            data = data.astype(np.float32)
            peak = np.max(np.abs(data)) if data.size else 0
            if peak > 1.5:
                data = data / 32768.0
        sf.write(tmp, data, int(sr))
        return load_waveform(tmp)
    return load_waveform(audio)


def build_predictors() -> tuple[SVMPredictor | None, CNNPredictor | None, str]:
    warnings = []
    svm = cnn = None
    try:
        svm = SVMPredictor()
    except FileNotFoundError as exc:
        warnings.append(str(exc))
    try:
        cnn = CNNPredictor()
    except FileNotFoundError as exc:
        warnings.append(str(exc))
    return svm, cnn, "\n".join(warnings)


SVM_MODEL, CNN_MODEL, LOAD_WARN = build_predictors()


def _format_proba(commands, proba: np.ndarray) -> dict[str, float]:
    return {name: float(p) for name, p in zip(commands, proba)}


def recognize(audio):
    if audio is None:
        return "", "请先录音或上传 wav 文件。", {}, {}
    if LOAD_WARN and SVM_MODEL is None and CNN_MODEL is None:
        raise gr.Error(LOAD_WARN)
    try:
        y = _load_from_input(audio)
    except Exception as exc:  # noqa: BLE001
        raise gr.Error(f"音频读取失败：{exc}") from exc

    if not np.isfinite(y).all():
        raise gr.Error("音频包含非有限值，请更换有效 wav。")
    if float(np.sqrt(np.mean(y*y))) < 1e-6:
        raise gr.Error("检测到静音或音量过低，请重新录音。")
    lines = []
    svm_proba = {c: 0.0 for c in COMMANDS}
    cnn_proba = {c: 0.0 for c in COMMANDS}
    headline = "未能得到预测"

    if SVM_MODEL is not None:
        label, conf, proba = SVM_MODEL.predict_wave(y)
        svm_proba = _format_proba(SVM_MODEL.commands, proba)
        lines.append(f"SVM（{SVM_MODEL.kernel}, C={SVM_MODEL.C}）：**{label}**　置信度 {conf:.1%}")
        headline = f"{label}（SVM {conf:.1%}）"

    if CNN_MODEL is not None:
        label, conf, proba = CNN_MODEL.predict_wave(y)
        cnn_proba = _format_proba(CNN_MODEL.commands, proba)
        lines.append(f"小型 CNN：**{label}**　置信度 {conf:.1%}")
        headline = f"{label}（CNN {conf:.1%}）"

    detail = "\n\n".join(lines)
    if LOAD_WARN:
        detail += f"\n\n注意：{LOAD_WARN}"
    return headline, detail, svm_proba, cnn_proba


def build_interface() -> gr.Blocks:
    desc = (
        "本演示对应《语音信号处理》课程大作业第 26 题："
        "基于语音特征的智能家居语音指令识别。\n"
        "可选指令：on, off, yes, no, up, down, stop, go, left, right。\n"
        "请上传 16 kHz 左右的 wav，或直接用麦克风说一条约 1 秒的英文指令。"
    )
    with gr.Blocks(title="智能家居语音指令识别") as demo:
        gr.Markdown("# 智能家居语音指令识别\n" + desc)
        if LOAD_WARN:
            gr.Markdown(f"**模型加载提示：** {LOAD_WARN}")
        with gr.Row():
            audio = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="录音或上传 wav",
            )
            with gr.Column():
                headline = gr.Textbox(label="主结果（小型 CNN 优先）", interactive=False)
                detail = gr.Markdown(label="对照说明")
        gr.Examples(examples=[[str(ROOT / "samples" / f"{c}.wav")] for c in COMMANDS], inputs=audio, label="公开验证集演示音频（非独立测试，不计算正式指标）")
        with gr.Row():
            svm_label = gr.Label(label="SVM 各类概率", num_top_classes=10)
            cnn_label = gr.Label(label="小型 CNN 各类概率", num_top_classes=10)
        btn = gr.Button("识别", variant="primary")
        btn.click(recognize, inputs=audio, outputs=[headline, detail, svm_label, cnn_label], api_name="recognize")
        audio.change(recognize, inputs=audio, outputs=[headline, detail, svm_label, cnn_label])
        gr.Markdown(
            "说明：系统会将音频重采样到 16 kHz 并补齐/截断为 1 秒。"
            "SVM 使用 MFCC 统计特征，CNN 使用对数 Mel 谱。正式指标请以测试集评估结果为准。仅支持十类英文指令；静音与无关词不具备可靠拒识，不连接真实家电。"
        )
    return demo


if __name__ == "__main__":
    app = build_interface()
    app.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)
