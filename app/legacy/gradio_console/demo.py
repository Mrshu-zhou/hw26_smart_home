"""智能家居语音实验控制台：保留原模型推理，提供中文控制台界面。"""

from __future__ import annotations

import html
import io
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.audio import load_waveform, logmel_spectrogram
from src.config import COMMANDS, METRICS_DIR, PROJECT_ROOT, SAMPLE_RATE
from src.predict import CNNPredictor, SVMPredictor
from src.utils import setup_matplotlib

COMMAND_ZH = {
    "on": "开启",
    "off": "关闭",
    "yes": "确认",
    "no": "否定",
    "up": "向上",
    "down": "向下",
    "stop": "停止",
    "go": "开始",
    "left": "向左",
    "right": "向右",
}

# 模拟家居面板：只反映识别结果，不连接真实设备。
DEVICE_KEYS = ("light", "shade", "motion", "confirm")
DEVICE_LABELS = {"light": "照明", "shade": "窗帘", "motion": "行动", "confirm": "确认"}
COMMAND_DEVICE = {
    "on": ("light", "已打开（模拟）"),
    "off": ("light", "已关闭（模拟）"),
    "up": ("shade", "上升（模拟）"),
    "down": ("shade", "下降（模拟）"),
    "go": ("motion", "前进（模拟）"),
    "stop": ("motion", "停止（模拟）"),
    "left": ("motion", "向左（模拟）"),
    "right": ("motion", "向右（模拟）"),
    "yes": ("confirm", "已确认（模拟）"),
    "no": ("confirm", "已取消（模拟）"),
}


def _load_from_input(audio) -> np.ndarray:
    if audio is None:
        raise ValueError("请先录音或上传 wav 文件。")
    if isinstance(audio, (tuple, list)) and len(audio) == 2:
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


def load_frozen_metrics() -> dict:
    path = METRICS_DIR / "test_metrics.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "n_test": data.get("n_test"),
        "svm_acc": data.get("svm", {}).get("accuracy"),
        "svm_f1": data.get("svm", {}).get("macro_f1"),
        "cnn_acc": data.get("cnn", {}).get("accuracy"),
        "cnn_f1": data.get("cnn", {}).get("macro_f1"),
        "note": data.get("note", ""),
    }


SVM_MODEL, CNN_MODEL, LOAD_WARN = build_predictors()
FROZEN = load_frozen_metrics()
CSS = (ROOT / "app" / "static" / "console.css").read_text(encoding="utf-8")
setup_matplotlib()


def _format_proba(commands, proba: np.ndarray) -> dict[str, float]:
    return {name: float(p) for name, p in zip(commands, proba)}


def _pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.2f}%"


def recognize(audio):
    """保持原有接口：主文案、对照说明、SVM/CNN 各类概率。供 API 调用。"""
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
    if float(np.sqrt(np.mean(y * y))) < 1e-6:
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


def _empty_plots() -> tuple[None, None]:
    return None, None


def _analysis_plots(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    times = np.arange(len(y)) / SAMPLE_RATE
    fig, ax = plt.subplots(figsize=(7.2, 1.7), layout="constrained")
    fig.patch.set_facecolor("#182230")
    ax.set_facecolor("#182230")
    ax.plot(times, y, color="#7ED6C3", linewidth=0.8)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("时间 / s", color="#8A96A6")
    ax.set_ylabel("幅度", color="#8A96A6")
    ax.tick_params(colors="#8A96A6")
    for spine in ax.spines.values():
        spine.set_color("#2C3A4C")
    wave = _fig_to_array(fig)
    plt.close(fig)

    logmel = logmel_spectrogram(y)
    fig, ax = plt.subplots(figsize=(7.2, 2.2), layout="constrained")
    fig.patch.set_facecolor("#182230")
    ax.set_facecolor("#182230")
    im = ax.imshow(logmel, origin="lower", aspect="auto", cmap="magma")
    ax.set_xlabel("帧", color="#8A96A6")
    ax.set_ylabel("Mel", color="#8A96A6")
    ax.tick_params(colors="#8A96A6")
    cb = fig.colorbar(im, ax=ax, fraction=0.046)
    cb.ax.tick_params(colors="#8A96A6")
    for spine in ax.spines.values():
        spine.set_color("#2C3A4C")
    mel = _fig_to_array(fig)
    plt.close(fig)
    return wave, mel


def _fig_to_array(fig) -> np.ndarray:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, facecolor=fig.get_facecolor())
    buf.seek(0)
    import matplotlib.image as mpimg

    return mpimg.imread(buf)


def _verdict_html(cnn_label: str | None, cnn_conf: float, svm_label: str | None, svm_conf: float) -> str:
    if not cnn_label and not svm_label:
        return '<div class="verdict"><p class="idle">等待指令。录音、上传，或点选右侧公开样本。</p></div>'
    primary = cnn_label or svm_label or ""
    conf = cnn_conf if cnn_label else svm_conf
    source = "小型 CNN（主结果）" if cnn_label else "SVM"
    zh = COMMAND_ZH.get(primary, "")
    disagree = ""
    if cnn_label and svm_label and cnn_label != svm_label:
        disagree = (
            f'<p class="disagree">对照不一致：SVM 判断为 {html.escape(svm_label)} '
            f"（{COMMAND_ZH.get(svm_label, '')}，{svm_conf:.1%}）。面板按 CNN 主结果作模拟显示。</p>"
        )
    width = max(0.0, min(100.0, conf * 100.0))
    return f"""
    <div class="verdict">
      <p class="word">{html.escape(primary)}</p>
      <p class="zh">{html.escape(zh)}</p>
      <p class="meta">{html.escape(source)}　置信度 {conf:.1%}</p>
      <div class="conf-track" aria-hidden="true"><div class="conf-fill" style="width:{width:.1f}%"></div></div>
      {disagree}
    </div>
    """


def _device_html(label: str | None) -> str:
    states = {key: "待机" for key in DEVICE_KEYS}
    active = None
    if label in COMMAND_DEVICE:
        key, text = COMMAND_DEVICE[label]
        states[key] = text
        active = key
    rooms = []
    for key in DEVICE_KEYS:
        cls = "room active" if key == active else "room"
        rooms.append(
            f'<div class="{cls}"><p class="name">{DEVICE_LABELS[key]}</p>'
            f'<p class="state">{html.escape(states[key])}</p></div>'
        )
    return f"""
    <section class="home-board">
      <header>
        <h2>家居状态预览</h2>
        <span class="tag">模拟，不控制真实设备</span>
      </header>
      <div class="rooms">{''.join(rooms)}</div>
    </section>
    """


def _compare_html(title: str, subtitle: str, proba: dict[str, float], winner: str | None) -> str:
    rows = []
    for name in COMMANDS:
        value = float(proba.get(name, 0.0))
        width = max(0.0, min(100.0, value * 100.0))
        cls = "bar-fill win" if winner and name == winner else "bar-fill"
        rows.append(
            f'<div class="bar-row"><span class="k">{html.escape(name)}</span>'
            f'<div class="bar-track"><div class="{cls}" style="width:{width:.1f}%"></div></div>'
            f'<span class="v">{value:.1%}</span></div>'
        )
    return f"""
    <article>
      <h3>{html.escape(title)}</h3>
      <p class="score">{html.escape(subtitle)}</p>
      {''.join(rows)}
    </article>
    """


def _metrics_subtitle(kind: str, kernel_note: str = "") -> str:
    if kind == "svm":
        acc, f1 = FROZEN.get("svm_acc"), FROZEN.get("svm_f1")
        note = f"独立测试准确率 {_pct(acc)}，宏平均 F1 {_pct(f1)}"
        return f"{kernel_note}　{note}" if kernel_note else note
    acc, f1 = FROZEN.get("cnn_acc"), FROZEN.get("cnn_f1")
    return f"独立测试准确率 {_pct(acc)}，宏平均 F1 {_pct(f1)}"


def recognize_console(audio):
    if audio is None:
        return (
            _verdict_html(None, 0.0, None, 0.0),
            _device_html(None),
            "<div class='compare'></div>",
            "请先录音、上传 wav，或选择一条公开样本。",
            None,
            None,
        )
    headline, detail, svm_proba, cnn_proba = recognize(audio)
    # recognize 已完成校验；为绘图再读一次波形
    y = _load_from_input(audio)
    svm_label = max(svm_proba, key=svm_proba.get) if svm_proba else None
    cnn_label = max(cnn_proba, key=cnn_proba.get) if cnn_proba else None
    svm_conf = svm_proba.get(svm_label, 0.0) if svm_label else 0.0
    cnn_conf = cnn_proba.get(cnn_label, 0.0) if cnn_label else 0.0
    if CNN_MODEL is None:
        cnn_label, cnn_conf = None, 0.0
    if SVM_MODEL is None:
        svm_label, svm_conf = None, 0.0

    svm_note = ""
    if SVM_MODEL is not None:
        svm_note = f"线性核，C={SVM_MODEL.C}" if SVM_MODEL.kernel == "linear" else f"{SVM_MODEL.kernel}，C={SVM_MODEL.C}"
    compare = (
        '<div class="compare">'
        + _compare_html("SVM", _metrics_subtitle("svm", svm_note), svm_proba, svm_label)
        + _compare_html("小型 CNN", _metrics_subtitle("cnn"), cnn_proba, cnn_label)
        + "</div>"
    )
    wave, mel = _analysis_plots(y)
    status = detail.replace("**", "")
    return (
        _verdict_html(cnn_label, cnn_conf, svm_label, svm_conf),
        _device_html(cnn_label or svm_label),
        compare,
        status,
        wave,
        mel,
    )


def load_sample(name: str):
    path = ROOT / "samples" / f"{name}.wav"
    if not path.is_file():
        raise gr.Error(f"未找到公开样本 {name}.wav")
    return str(path)


def _header_html() -> str:
    return """
    <div class="console-header">
      <div>
        <h1>智能家居语音实验控制台</h1>
        <p>用约一秒的英文指令做十类闭集识别。主结果来自小型 CNN，并与 SVM 对照。面板仅模拟家居动作，不连接真实电器。</p>
      </div>
      <div class="sim-flag">模拟演示 · 不控制真实设备</div>
    </div>
    """


def _commands_html() -> str:
    chips = "".join(
        f"<span>{html.escape(name)} {html.escape(COMMAND_ZH[name])}</span>" for name in COMMANDS
    )
    return f'<p class="note" style="margin:0 0 .35rem">可用指令（请说英文词）</p><div class="cmd-list">{chips}</div>'


def _notes_html() -> str:
    n = FROZEN.get("n_test") or "—"
    note = html.escape(FROZEN.get("note") or "测试集仅评估一次，未用于调参。")
    return f"""
    <div class="prose">
      <h2>冻结测试指标</h2>
      <p>以下数字来自已保存的独立测试结果，不是本页实时刷新的运行指标。</p>
      <table>
        <tr><th>模型</th><th>准确率</th><th>宏平均 F1</th><th>测试条数</th></tr>
        <tr><td>SVM（线性核，C=10）</td><td>{_pct(FROZEN.get('svm_acc'))}</td><td>{_pct(FROZEN.get('svm_f1'))}</td><td>{html.escape(str(n))}</td></tr>
        <tr><td>小型 CNN</td><td>{_pct(FROZEN.get('cnn_acc'))}</td><td>{_pct(FROZEN.get('cnn_f1'))}</td><td>{html.escape(str(n))}</td></tr>
      </table>
      <p>{note}</p>
      <h2>使用与限制</h2>
      <p>音频会重采样到 16 kHz，并补齐或截断为 1 秒。公开样本来自 Speech Commands 验证集，只供演示，不计入正式指标。</p>
      <p>本系统没有可靠的静音或无关词拒识；除明确拒绝的过低音量外，其他输入也会被分进十类之一。家居面板是示意图，不向任何设备发送控制命令。</p>
      <h2>实验材料</h2>
      <p>完整方法、错误分析与报告草稿在项目 <code>reports/</code> 与 <code>results/</code> 目录，不放在识别首页。</p>
    </div>
    """


def build_interface() -> gr.Blocks:
    theme = gr.themes.Base(
        font=gr.themes.GoogleFont("IBM Plex Sans"),
        font_mono=gr.themes.GoogleFont("IBM Plex Sans"),
        primary_hue="teal",
        neutral_hue="slate",
    ).set(
        body_background_fill="#101820",
        body_text_color="#E6EDF5",
        block_background_fill="#182230",
        block_border_color="#2C3A4C",
        border_color_primary="#2C3A4C",
        button_primary_background_fill="#7ED6C3",
        button_primary_text_color="#102018",
    )
    with gr.Blocks(title="智能家居语音实验控制台", theme=theme, css=CSS, fill_width=True) as demo:
        gr.HTML(_header_html())
        if LOAD_WARN:
            gr.Markdown(f"**模型加载提示：** {LOAD_WARN}")
        with gr.Tabs():
            with gr.Tab("识别控制台"):
                with gr.Row():
                    with gr.Column(scale=5):
                        audio = gr.Audio(
                            sources=["microphone", "upload"],
                            type="filepath",
                            label="录音或上传 wav",
                        )
                        run_btn = gr.Button("识别指令", variant="primary")
                        gr.HTML(_commands_html())
                        with gr.Row(elem_classes=["sample-row"]):
                            sample_buttons = []
                            for name in COMMANDS:
                                sample_buttons.append(
                                    gr.Button(f"{name} {COMMAND_ZH[name]}", size="sm")
                                )
                        gr.Markdown("公开验证集样本，仅供演示，不计算正式指标。")
                    with gr.Column(scale=7):
                        verdict = gr.HTML(_verdict_html(None, 0.0, None, 0.0))
                        devices = gr.HTML(_device_html(None))
                        compare = gr.HTML("<div class='compare'></div>")
                        status = gr.Markdown("", elem_classes=["status-line"])
                with gr.Accordion("音频分析（可选）", open=False):
                    gr.Markdown("对当前 1 秒输入绘制波形与对数 Mel 谱，便于对照识别结果。")
                    with gr.Row():
                        wave = gr.Image(label="波形", type="numpy")
                        mel = gr.Image(label="对数 Mel 谱", type="numpy")
            with gr.Tab("实验说明"):
                gr.HTML(_notes_html())

        # 隐藏但保留原 API 输出，兼容已有验收脚本。
        with gr.Row(visible=False):
            api_headline = gr.Textbox(label="headline")
            api_detail = gr.Markdown()
            api_svm = gr.Label(num_top_classes=10)
            api_cnn = gr.Label(num_top_classes=10)

        ui_outs = [verdict, devices, compare, status, wave, mel]
        api_outs = [api_headline, api_detail, api_svm, api_cnn]
        run_btn.click(recognize_console, inputs=audio, outputs=ui_outs)
        run_btn.click(recognize, inputs=audio, outputs=api_outs, api_name="recognize")
        audio.change(recognize_console, inputs=audio, outputs=ui_outs)
        audio.change(recognize, inputs=audio, outputs=api_outs)

        for name, btn in zip(COMMANDS, sample_buttons):
            btn.click(lambda n=name: load_sample(n), outputs=audio)

    return demo


if __name__ == "__main__":
    app = build_interface()
    app.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True, share=False)
