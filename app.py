from html import escape

import gradio as gr
from PIL import Image

from common import RUNS
from inference import predict


def checkpoints():
    return {p.parent.name: p for p in sorted(RUNS.glob("*/best.pt"), reverse=True)}


def recognize(drawing, names):
    available = checkpoints()
    if not names or any(name not in available for name in names):
        return None, "请先训练模型并选择实验。"
    image = drawing.get("composite") if drawing else None
    preview, scores = predict(image, [available[name] for name in names])
    if preview is None:
        return None, "请在画板上写一个数字。"
    cards = []
    for name, probs in zip(names, scores):
        top = probs.index(max(probs))
        bars = "".join(
            f'<div style="display:flex;align-items:center;gap:12px">{i}'
            f'<progress style="flex:1;accent-color:{"#0d9488" if i == top else "#94a3b8"}" '
            f'max="1" value="{p}"></progress><span style="width:58px">{p:.1%}</span></div>'
            for i, p in enumerate(probs)
        )
        cards.append(f'<section style="flex:1;min-width:220px"><small>{escape(name)}</small>'
                     f'<h2>预测 {top} · {max(probs):.1%}</h2>{bars}</section>')
    return preview.resize((168, 168), Image.Resampling.NEAREST), (
        '<div style="display:flex;gap:24px;flex-wrap:wrap">' + "".join(cards) + "</div>")


def interface():
    names = list(checkpoints())
    defaults = {}
    for name in names:
        defaults.setdefault(name.rsplit("_", 3)[0], name)
    with gr.Blocks(title="手写数字实验室") as demo:
        gr.Markdown("# 手写数字实验室\n写一个 0–9 的数字，比较不同模型对同一张图的判断。")
        select = gr.CheckboxGroup(names, value=list(defaults.values()), label="选择实验")
        if not names:
            gr.Markdown("尚无权重。请先运行训练脚本，再重新启动应用。")
        with gr.Row():
            with gr.Column(min_width=280, scale=1):
                pad = gr.Sketchpad(type="pil", canvas_size=(280, 280), label="手写区",
                                   brush=gr.Brush(default_size=18, colors=["#000000"], color_mode="fixed"))
                run = gr.Button("识别", variant="primary")
                preview = gr.Image(label="模型输入 · 28 × 28", interactive=False, height=190)
            with gr.Column(scale=2):
                results = gr.HTML()
        for event in (run.click, pad.change, select.change):
            event(recognize, [pad, select], [preview, results], trigger_mode="always_last")
    return demo


if __name__ == "__main__":
    interface().launch()
