from collections import Counter
import html

import gradio as gr
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.transforms.functional import to_tensor

from models.model_loader import faster_rcnn
from data.datareader import train_valid_sets
from configs.config import DEVICE


# Load the class mapping and trained model once when the app starts.
train_dataset, _ = train_valid_sets()
IDX_TO_CLASS = train_dataset.IDX_TO_CLASS
model = faster_rcnn()
model.eval()


CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root {
  --bg:#0b0d10; --sidebar:#080a0d; --panel:#11151b; --panel2:#171c23;
  --line:#252c35; --muted:#929ba8; --text:#f3f5f7; --green:#42d6a0;
}
html, body { margin:0 !important; padding:0 !important; background:var(--bg) !important; }
.gradio-container {
  width:100% !important; max-width:none !important; min-height:100vh !important;
  padding:0 !important; margin:0 !important; background:var(--bg) !important;
  color:var(--text) !important; font-family:Inter,sans-serif !important;
}
#app-shell { display:flex !important; flex-wrap:nowrap !important; gap:0 !important; min-height:100vh !important; }
#sidebar {
  flex:0 0 205px !important; width:205px !important; min-width:205px !important;
  background:var(--sidebar); border-right:1px solid var(--line);
  min-height:100vh; padding:20px 13px !important; box-sizing:border-box !important;
}
#brand { font-size:19px; font-weight:800; letter-spacing:-.5px; padding:5px 9px 24px; }
#brand span { color:var(--green); }
.nav-btn { margin:4px 0 !important; }
.nav-btn button {
  width:100% !important; min-height:39px !important; justify-content:flex-start !important;
  text-align:left !important; border:1px solid transparent !important; border-radius:8px !important;
  background:transparent !important; color:#c4cbd4 !important; font-size:12px !important;
  font-weight:500 !important; padding:8px 11px !important; box-shadow:none !important;
}
.nav-btn button:hover { background:#171c23 !important; border-color:#252c35 !important; }
#main-content {
  flex:1 1 0 !important; min-width:0 !important; width:calc(100% - 205px) !important;
  height:100vh !important; overflow-y:auto !important; padding:15px 20px 16px !important;
  box-sizing:border-box !important; gap:10px !important;
}
#topline { border-bottom:1px solid var(--line); padding:0 2px 10px; }
.eyebrow { color:var(--muted); font-size:10px; letter-spacing:.5px; }
#page-title { font-size:21px; font-weight:750; letter-spacing:-.6px; margin:0; }
#page-subtitle { color:var(--muted); font-size:11px; margin-top:3px; }
#metrics-row { display:flex !important; flex-wrap:nowrap !important; gap:10px !important; }
#metrics-row > * { flex:1 1 0 !important; min-width:0 !important; }
.metric-card { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:10px 13px; min-height:72px; box-sizing:border-box; }
.metric-label { color:var(--muted); font-size:10px; margin-bottom:6px; }
.metric-value { color:var(--text); font-size:21px; line-height:1.1; font-weight:700; letter-spacing:-.5px; }
.metric-note { color:#7d8997; font-size:9px; margin-top:4px; }
.section-title { font-size:15px; font-weight:700; margin:0; }
.section-subtitle { color:var(--muted); font-size:10px; margin-top:3px; }
#toolbar { display:flex !important; align-items:end !important; gap:12px !important; }
#toolbar > * { min-width:0 !important; }
#confidence-wrap { flex:1 1 auto !important; max-width:420px !important; }
#workspace-row { display:flex !important; flex-wrap:nowrap !important; align-items:stretch !important; gap:11px !important; }
#workspace-row > #input-panel, #workspace-row > #output-panel { flex:1 1 0 !important; min-width:0 !important; }
#workspace-row > #side-panel { flex:0 0 225px !important; width:225px !important; min-width:205px !important; }
.image-panel, #side-panel .stat-box, .info-card {
  background:var(--panel); border:1px solid var(--line); border-radius:11px;
  padding:10px !important; box-sizing:border-box !important;
}
.image-panel { gap:6px !important; }
.image-panel .image-container { background:#090c10 !important; border:1px dashed #343d49 !important; border-radius:8px !important; }
.image-panel .label-wrap, .image-panel label { font-size:11px !important; }
#side-panel { gap:8px !important; }
.stat-box { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:10px 12px; }
.stat-heading { color:var(--muted); font-size:10px; }
.stat-number { font-size:23px; line-height:1.1; font-weight:750; margin-top:4px; }
.class-row { display:flex; justify-content:space-between; align-items:center; gap:8px; padding:6px 0; border-bottom:1px solid #222a33; font-size:11px; }
.class-row:last-child { border-bottom:0; }
.class-left { display:flex; align-items:center; gap:7px; }
.dot { width:7px; height:7px; border-radius:50%; display:inline-block; }
.class-count { color:#dfe5eb; font-weight:700; }
.primary-btn button { background:var(--green) !important; color:#07130f !important; border:0 !important; font-weight:700 !important; min-height:36px; font-size:12px !important; }
.secondary-btn button { background:#202731 !important; border:1px solid #303a46 !important; color:#edf1f5 !important; min-height:36px; font-size:12px !important; }
label, .wrap label { color:#dfe5eb !important; font-size:11px !important; }
input, textarea { background:#0d1117 !important; border-color:#303945 !important; }
.dataframe { border:1px solid var(--line) !important; border-radius:9px !important; overflow:hidden; }
footer { display:none !important; }
.gradio-container .prose h1, .gradio-container .prose h2, .gradio-container .prose h3 { color:var(--text) !important; }
.page-content { gap:12px !important; }
.info-card { padding:15px !important; }
.info-title { color:var(--text); font-size:13px; font-weight:700; margin-bottom:6px; }
.info-text { color:var(--muted); font-size:11px; line-height:1.6; }
@media (max-width: 1100px) {
  #sidebar { flex-basis:175px !important; width:175px !important; min-width:175px !important; }
  #main-content { width:calc(100% - 175px) !important; padding:13px !important; }
  #workspace-row > #side-panel { flex-basis:190px !important; width:190px !important; min-width:180px !important; }
  .metric-value { font-size:18px; }
}
@media (max-width: 820px) {
  #app-shell, #workspace-row, #metrics-row { flex-wrap:wrap !important; }
  #sidebar { flex:1 1 100% !important; width:100% !important; min-width:0 !important; max-width:none !important; min-height:auto !important; }
  #main-content { width:100% !important; height:auto !important; overflow:visible !important; }
  #workspace-row > #input-panel, #workspace-row > #output-panel, #workspace-row > #side-panel { flex:1 1 100% !important; width:100% !important; min-width:0 !important; }
  #metrics-row > * { flex:1 1 calc(50% - 8px) !important; }
}
"""


def load_font(size: int):
    for path in (r"C:\Windows\Fonts\arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def class_name(class_id: int) -> str:
    return str(IDX_TO_CLASS.get(class_id, IDX_TO_CLASS.get(str(class_id), f"Class {class_id}")))


def color_for_class(class_id: int):
    palette = ["#42d6a0", "#55a6ff", "#bd83ff", "#ffad55", "#ff6685", "#e6d65c", "#43c7d8"]
    return palette[class_id % len(palette)]


def annotate_image(image: Image.Image, detections):
    annotated = image.copy().convert("RGB")
    draw = ImageDraw.Draw(annotated)
    width, height = annotated.size
    font_size = max(16, int(min(width, height) * 0.032))
    line_width = max(3, int(min(width, height) * 0.005))
    font = load_font(font_size)
    padding = max(5, font_size // 5)

    for item in detections:
        x1, y1, x2, y2 = item["box"]
        color = color_for_class(item["class_id"])
        label = f'{item["class"]}: {item["score"]:.0%}'
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)
        bbox = draw.textbbox((0, 0), label, font=font)
        label_w = bbox[2] - bbox[0] + padding * 2
        label_h = bbox[3] - bbox[1] + padding * 2
        label_x = max(0, min(int(x1), width - label_w))
        label_y = int(y1) - label_h if y1 - label_h >= 0 else min(int(y1), height - label_h)
        draw.rounded_rectangle((label_x, label_y, label_x + label_w, label_y + label_h), radius=5, fill=color)
        draw.text((label_x + padding - bbox[0], label_y + padding - bbox[1]), label, fill="#071018", font=font)
    return annotated


def make_summary_html(detections):
    counts = Counter(item["class"] for item in detections)
    if not detections:
        rows = '<div class="section-subtitle" style="padding:10px 0">No objects passed this confidence threshold.</div>'
    else:
        rows = "".join(
            f'<div class="class-row"><div class="class-left"><span class="dot" style="background:{color_for_class(next((d["class_id"] for d in detections if d["class"] == name), 0))}"></span><span>{html.escape(name)}</span></div><span class="class-count">{count}</span></div>'
            for name, count in counts.most_common()
        )
    return f'''
    <div class="stat-box">
      <div class="stat-heading">Objects detected</div><div class="stat-number">{len(detections)}</div>
      <div class="section-subtitle">Above selected confidence</div>
    </div>
    <div class="stat-box">
      <div class="stat-heading">Unique classes</div><div class="stat-number">{len(counts)}</div>
      <div class="section-subtitle">Different categories in this image</div>
    </div>
    <div class="stat-box">
      <div class="stat-heading" style="margin-bottom:5px">Class distribution</div>{rows}
    </div>'''


def predict(image, confidence):
    if image is None:
        empty = '<div class="section-subtitle">Upload an image, then click Run Detection.</div>'
        return None, empty, [], {"message": "Please upload an image first."}

    image = image.convert("RGB")
    image_tensor = to_tensor(image).to(DEVICE)
    with torch.inference_mode():
        output = model([image_tensor])[0]

    boxes = output["boxes"].detach().cpu().tolist()
    labels = output["labels"].detach().cpu().tolist()
    scores = output["scores"].detach().cpu().tolist()
    detections = []
    for box, label, score in zip(boxes, labels, scores):
        if score < confidence:
            continue
        detections.append({
            "class_id": int(label), "class": class_name(int(label)),
            "score": float(score), "box": [round(float(v), 2) for v in box],
        })

    annotated = annotate_image(image, detections)
    summary = make_summary_html(detections)
    table = [[d["class"], f'{d["score"]:.4f}', *d["box"]] for d in detections]
    result_json = {
        "device": str(DEVICE), "confidence_threshold": float(confidence),
        "total_objects": len(detections),
        "unique_classes": len(set(d["class"] for d in detections)),
        "detections": detections,
    }
    return annotated, summary, table, result_json


def navigate(page):
    return (
        gr.update(visible=page == "detection"),
        gr.update(visible=page == "overview"),
        gr.update(visible=page == "evaluation"),
        gr.update(visible=page == "docs"),
    )


with gr.Blocks(title="Faster R-CNN | VisionLab", fill_height=True) as demo:
    with gr.Row(elem_id="app-shell"):
        with gr.Column(scale=0, min_width=205, elem_id="sidebar"):
            gr.HTML("<div id='brand'><span>◈</span> VisionLab</div>")
            nav_detection = gr.Button("◈   Object Detection", elem_classes=["nav-btn"])
            nav_overview = gr.Button("▦   Model Overview", elem_classes=["nav-btn"])
            nav_evaluation = gr.Button("◷   Evaluation", elem_classes=["nav-btn"])
            nav_docs = gr.Button("⌘   Documentation", elem_classes=["nav-btn"])
            gr.HTML("<div style='height:38vh'></div><div style='padding:12px;color:#87919e;font-size:11px;line-height:1.7'>Powered by PyTorch<br>Faster R-CNN · ResNet50-FPN</div>")

        with gr.Column(scale=1, elem_id="main-content"):
            # Object Detection page
            with gr.Column(visible=True, elem_classes=["page-content"]) as detection_page:
                gr.HTML("""
                <div id="topline">
                  <div class="eyebrow">WORKSPACE / COMPUTER VISION</div>
                  <div style="display:flex;align-items:center;gap:10px;margin-top:8px;flex-wrap:wrap">
                    <h1 id="page-title">Faster R-CNN Detector</h1>
                    <span style="background:#123b30;color:#58e0ad;padding:4px 9px;border-radius:20px;font-size:10px;font-weight:700">● MODEL READY</span>
                  </div>
                  <div id="page-subtitle">Upload an image and inspect model predictions in one workspace.</div>
                </div>
                """)
                with gr.Row(elem_id="metrics-row"):
                    gr.HTML("<div class='metric-card' style='width:100%'><div class='metric-label'>mAP @ 0.50</div><div class='metric-value'>0.6895</div><div class='metric-note'>Validation · 3 epochs</div></div>")
                    gr.HTML("<div class='metric-card' style='width:100%'><div class='metric-label'>mAP @ 0.75</div><div class='metric-value'>0.4363</div><div class='metric-note'>Validation performance</div></div>")
                    gr.HTML("<div class='metric-card' style='width:100%'><div class='metric-label'>mAP @ 0.50:0.95</div><div class='metric-value'>0.4108</div><div class='metric-note'>COCO-style metric</div></div>")
                    gr.HTML("<div class='metric-card' style='width:100%'><div class='metric-label'>Object Classes</div><div class='metric-value'>20</div><div class='metric-note'>Pascal VOC</div></div>")

                with gr.Row(elem_id="toolbar"):
                    with gr.Column(elem_id="confidence-wrap"):
                        confidence = gr.Slider(0.10, 0.90, value=0.50, step=0.01, label="Confidence threshold")
                    run_button = gr.Button("Run Detection", variant="primary", elem_classes=["primary-btn"])
                    clear_button = gr.Button("Clear", variant="secondary", elem_classes=["secondary-btn"])

                with gr.Row(elem_id="workspace-row"):
                    with gr.Column(elem_id="input-panel", elem_classes=["image-panel"]):
                        input_image = gr.Image(type="pil", label="Input image", height=330)
                    with gr.Column(elem_id="output-panel", elem_classes=["image-panel"]):
                        output_image = gr.Image(type="pil", label="Detection preview", interactive=False, height=330)
                    with gr.Column(elem_id="side-panel"):
                        summary = gr.HTML('''<div class="stat-box"><div class="stat-heading">Objects detected</div><div class="stat-number">—</div><div class="section-subtitle">Run detection to see results</div></div><div class="stat-box"><div class="stat-heading">Unique classes</div><div class="stat-number">—</div></div><div class="stat-box"><div class="stat-heading">Class distribution</div><div class="section-subtitle">Waiting for inference</div></div>''')

                with gr.Row():
                    with gr.Column():
                        with gr.Accordion("Detection details", open=False):
                            gr.Markdown("One row per detected object. Coordinates are measured in pixels.")
                            detections_table = gr.Dataframe(
                                headers=["Class", "Confidence", "X1", "Y1", "X2", "Y2"],
                                datatype=["str", "str", "number", "number", "number", "number"],
                                value=[], interactive=False, label="Detected objects",
                            )
                        with gr.Accordion("Raw prediction JSON", open=False):
                            json_output = gr.JSON(label="Inference output")

            # Model Overview page
            with gr.Column(visible=False, elem_classes=["page-content"]) as overview_page:
                gr.HTML("<div id='topline'><div class='eyebrow'>MODEL / INFORMATION</div><h1 id='page-title' style='margin-top:8px'>Model Overview</h1><div id='page-subtitle'>Architecture, dataset and inference configuration.</div></div>")
                with gr.Row():
                    gr.HTML("<div class='info-card' style='width:100%'><div class='info-title'>Architecture</div><div class='info-text'>Faster R-CNN with ResNet50-FPN backbone. The Region Proposal Network generates candidate regions, followed by RoI heads for classification and bounding-box refinement.</div></div>")
                    gr.HTML("<div class='info-card' style='width:100%'><div class='info-title'>Framework</div><div class='info-text'>PyTorch and Torchvision detection API. Model inference runs on the configured device: " + html.escape(str(DEVICE)) + ".</div></div>")
                with gr.Row():
                    gr.HTML("<div class='info-card' style='width:100%'><div class='info-title'>Dataset</div><div class='info-text'>Pascal VOC 2010 · 20 foreground classes + background. Training split: 4,998 images. Validation split: 5,105 images.</div></div>")
                    gr.HTML("<div class='info-card' style='width:100%'><div class='info-title'>Training setup</div><div class='info-text'>COCO-pretrained Faster R-CNN fine-tuned for Pascal VOC with a 21-class prediction head. Reported results are from 3 training epochs.</div></div>")

            # Evaluation page
            with gr.Column(visible=False, elem_classes=["page-content"]) as evaluation_page:
                gr.HTML("<div id='topline'><div class='eyebrow'>MODEL / PERFORMANCE</div><h1 id='page-title' style='margin-top:8px'>Evaluation</h1><div id='page-subtitle'>Validation metrics after 3 fine-tuning epochs.</div></div>")
                with gr.Row(elem_id="metrics-row"):
                    gr.HTML("<div class='metric-card' style='width:100%'><div class='metric-label'>mAP @ 0.50</div><div class='metric-value'>0.6895</div></div>")
                    gr.HTML("<div class='metric-card' style='width:100%'><div class='metric-label'>mAP @ 0.75</div><div class='metric-value'>0.4363</div></div>")
                    gr.HTML("<div class='metric-card' style='width:100%'><div class='metric-label'>mAP @ 0.50:0.95</div><div class='metric-value'>0.4108</div></div>")
                gr.Markdown("### Per-class AP")
                per_class_ap = [0.4839, 0.4365, 0.3046, 0.3007, 0.3539, 0.5607, 0.5134, 0.5190, 0.2829, 0.3542, 0.3100, 0.4597, 0.4349, 0.4617, 0.5066, 0.2650, 0.4538, 0.3216, 0.4534, 0.4396]
                ap_table = [[class_name(i + 1), value] for i, value in enumerate(per_class_ap)]
                gr.Dataframe(headers=["VOC Class", "Average Precision"], value=ap_table, datatype=["str", "number"], interactive=False, label="Class-wise validation AP")
                gr.Markdown("*Metrics are validation results from the current checkpoint. They are not live metrics recalculated from the uploaded image.*")

            # Documentation page
            with gr.Column(visible=False, elem_classes=["page-content"]) as docs_page:
                gr.HTML("<div id='topline'><div class='eyebrow'>PROJECT / GUIDE</div><h1 id='page-title' style='margin-top:8px'>Documentation</h1><div id='page-subtitle'>How to use the VisionLab detection workspace.</div></div>")
                gr.HTML("""
                <div class='info-card'><div class='info-title'>01 · Upload an image</div><div class='info-text'>Open Object Detection and upload a JPG, JPEG or PNG image in the Input image panel.</div></div>
                <div class='info-card'><div class='info-title'>02 · Set confidence threshold</div><div class='info-text'>Choose the minimum confidence score. Increasing the threshold filters out lower-confidence predictions.</div></div>
                <div class='info-card'><div class='info-title'>03 · Run detection</div><div class='info-text'>Click Run Detection. The model output appears beside the original image, with bounding boxes, class labels and confidence scores.</div></div>
                <div class='info-card'><div class='info-title'>04 · Inspect results</div><div class='info-text'>The right panel summarizes total detected objects, unique classes and per-class counts. Expand Detection details or Raw prediction JSON for more information.</div></div>
                """)

    nav_detection.click(lambda: navigate("detection"), outputs=[detection_page, overview_page, evaluation_page, docs_page])
    nav_overview.click(lambda: navigate("overview"), outputs=[detection_page, overview_page, evaluation_page, docs_page])
    nav_evaluation.click(lambda: navigate("evaluation"), outputs=[detection_page, overview_page, evaluation_page, docs_page])
    nav_docs.click(lambda: navigate("docs"), outputs=[detection_page, overview_page, evaluation_page, docs_page])

    run_button.click(
        fn=predict,
        inputs=[input_image, confidence],
        outputs=[output_image, summary, detections_table, json_output],
    )
    clear_button.click(
        fn=lambda: (None, None, '<div class="stat-box"><div class="stat-heading">Objects detected</div><div class="stat-number">—</div><div class="section-subtitle">Run detection to see results</div></div><div class="stat-box"><div class="stat-heading">Unique classes</div><div class="stat-number">—</div></div><div class="stat-box"><div class="stat-heading">Class distribution</div><div class="section-subtitle">Waiting for inference</div></div>', [], {}),
        outputs=[input_image, output_image, summary, detections_table, json_output],
    )


demo.launch(css=CSS, theme=gr.themes.Base())
