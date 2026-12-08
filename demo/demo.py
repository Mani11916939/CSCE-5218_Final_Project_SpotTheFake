
import os
import threading
from pathlib import Path
from functools import lru_cache
from html import escape

import gradio as gr
import numpy as np
import joblib
import torch
from torch import nn

from models import build, degrade, features


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(
    os.environ.get(
        "SPOT_RESULTS",
        Path(__file__).parent / "checkpoints"
    )
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.set_num_threads(min(4, os.cpu_count() or 1))

MODELS = {
    "Majority": "majority",
    "SVM": "svm",
    "CNN": "cnn",
    "ResNet-50": "resnet",
    "CLIP ViT-B/16": "clip_cached",
    "Compression-aware ResNet": "resnet_aug"
}

THRESHOLD = 0.5

# Training dataset is balanced.
# Ties are resolved by predicting Real (0).
MAJORITY_CLASS = 0

LOCK = threading.Lock()


# ============================================================
# 2. CLIP classification head
# ============================================================

class CLIPClassifier(nn.Module):

    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(512, 1)

    def forward(self, x):
        return self.classifier(x).flatten()


# ============================================================
# 3. Load trained SVM
# ============================================================

@lru_cache(maxsize=1)
def load_svm():

    path = (
        ROOT / "genimage" / "svm"
        / "42" / "model.joblib"
    )

    if not path.is_file():

        raise FileNotFoundError(
            f"Missing SVM checkpoint: {path}"
        )

    classifier = joblib.load(path)

    if list(classifier.classes_) != [0, 1]:

        raise ValueError(
            "Unexpected SVM class labels."
        )

    return classifier


# ============================================================
# 4. Load trained deep learning models
# ============================================================

@lru_cache(maxsize=4)
def load_model(name):

    key = MODELS[name]

    path = (
        ROOT / "genimage" / key
        / "42" / "best.pt"
    )

    if not path.is_file():

        raise FileNotFoundError(
            f"Missing checkpoint: {path}"
        )

    state = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    encoder = None

    # CLIP model
    if key == "clip_cached":

        import open_clip

        encoder, _, transform = (
            open_clip.create_model_and_transforms(
                "ViT-B-16",
                pretrained="openai"
            )
        )

        encoder = (
            encoder.to(DEVICE)
            .eval()
            .requires_grad_(False)
        )

        model = CLIPClassifier()

    # CNN and ResNet models
    else:

        architecture = (
            "cnn" if key == "cnn"
            else "resnet_random"
        )

        model, _, transform = build(
            architecture,
            224
        )

    model.load_state_dict(
        state,
        strict=True
    )

    model = model.to(DEVICE).eval()

    return model, transform, encoder


# ============================================================
# 5. Majority baseline inference
# ============================================================

def majority_scores(images):

    return [
        float(MAJORITY_CLASS)
        for _ in images
    ]


# ============================================================
# 6. SVM inference
# ============================================================

def svm_scores(images):

    classifier = load_svm()

    # Reuse the original handcrafted feature extraction.
    feature_vectors = []

    for image in images:

        image = image.convert("RGB")

        vector = features(
            image,
            224
        )

        feature_vectors.append(vector)

    x = np.stack(feature_vectors)

    # Column 1 corresponds to the fake class.
    probabilities = classifier.predict_proba(x)[:, 1]

    return probabilities.tolist()


# ============================================================
# 7. Deep learning inference
# ============================================================

@torch.inference_mode()
def deep_learning_scores(name, images):

    model, transform, encoder = load_model(name)

    x = torch.stack([
        transform(image)
        for image in images
    ]).to(DEVICE)

    # Extract normalized CLIP embeddings.
    if encoder is not None:

        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=DEVICE.type == "cuda"
        ):

            x = encoder.encode_image(x)

        x = torch.nn.functional.normalize(
            x.float(),
            dim=-1
        )

    logits = model(x).flatten()

    probabilities = torch.sigmoid(logits)

    return probabilities.cpu().tolist()


# ============================================================
# 8. Common inference function
# ============================================================

def scores(name, images):

    key = MODELS[name]

    if key == "majority":

        return majority_scores(images)

    if key == "svm":

        return svm_scores(images)

    return deep_learning_scores(
        name,
        images
    )


# ============================================================
# 9. Prediction label
# ============================================================

def get_prediction(score):

    return (
        "Fake"
        if score >= THRESHOLD
        else "Real"
    )


def prediction_badge(label):

    color = (
        "#008000"
        if label == "Real"
        else "#b22222"
    )

    return f"""
        <span style="
            color: {color};
            font-weight: bold;
        ">
            {label}
        </span>
    """


# ============================================================
# 10. Format percentage-point change
# ============================================================

def format_change(original, compressed):

    change = (
        compressed - original
    ) * 100

    # Avoid displaying -0.00 or +0.00.
    if round(change, 2) == 0:

        return "0.00 pp"

    return f"{change:+.2f} pp"


# ============================================================
# 11. Generate prediction results table
# ============================================================

def render_results(rows):

    changed_count = sum(
        get_prediction(original)
        != get_prediction(compressed)
        for _, original, compressed in rows
    )

    parts = [

        f"""
        <div style="
            font-family: Arial, sans-serif;
            color: #222222;
            background: #ffffff;
        ">

        <h3>Prediction Results</h3>

        <p style="font-size: 14px;">
            {changed_count} out of {len(rows)}
            models changed prediction.
        </p>

        <div style="overflow-x: auto;">

        <table style="
            width: 100%;
            border-collapse: collapse;
            font-size: 14px;
        ">

        <thead>

            <tr style="
                background: #eeeeee;
                text-align: left;
            ">

                <th style="
                    padding: 10px;
                    border: 1px solid #cccccc;
                ">
                    Detector
                </th>

                <th style="
                    padding: 10px;
                    border: 1px solid #cccccc;
                ">
                    Original
                </th>

                <th style="
                    padding: 10px;
                    border: 1px solid #cccccc;
                ">
                    Compressed
                </th>

                <th style="
                    padding: 10px;
                    border: 1px solid #cccccc;
                ">
                    Fake scores
                </th>

                <th style="
                    padding: 10px;
                    border: 1px solid #cccccc;
                ">
                    Change (pp)
                </th>

                <th style="
                    padding: 10px;
                    border: 1px solid #cccccc;
                ">
                    Prediction Status
                </th>

            </tr>

        </thead>

        <tbody>
        """
    ]

    for name, original, compressed in rows:

        original_prediction = get_prediction(
            original
        )

        compressed_prediction = get_prediction(
            compressed
        )

        prediction_changed = (
            original_prediction
            != compressed_prediction
        )

        score_change = format_change(
            original,
            compressed
        )

        # Highlight classification changes.
        row_style = (
            "background: #fff9db;"
            if prediction_changed
            else "background: #ffffff;"
        )

        if prediction_changed:

            status = """
                <span style="
                    color: #854d0e;
                    font-weight: bold;
                ">
                    Changed
                </span>
            """

        else:

            status = "Unchanged"

        # Display numerical fake scores only.
        fake_scores = f"""
            <div style="line-height: 1.8;">
                Original: {original * 100:.2f}%<br>
                Compressed: {compressed * 100:.2f}%
            </div>
        """

        cells = [

            escape(name),

            prediction_badge(
                original_prediction
            ),

            prediction_badge(
                compressed_prediction
            ),

            fake_scores,

            score_change,

            status
        ]

        row_html = f'<tr style="{row_style}">'

        for cell in cells:

            row_html += f"""
                <td style="
                    padding: 10px;
                    border: 1px solid #cccccc;
                    vertical-align: middle;
                ">
                    {cell}
                </td>
            """

        row_html += "</tr>"

        parts.append(row_html)

    parts.append("""
        </tbody>
        </table>
        </div>

        <p style="
            font-size: 12px;
            color: #555555;
            margin-top: 10px;
        ">
            Change (pp) = Compressed fake score
            - Original fake score.
            Classification threshold: 50%.
        </p>

        </div>
    """)

    return "".join(parts)


# ============================================================
# 12. Analyze original and compressed images
# ============================================================

def analyze(image, quality, selected):

    if image is None:

        raise gr.Error(
            "Please upload an image."
        )

    if not selected:

        raise gr.Error(
            "Please select at least one detector."
        )

    original = image.convert("RGB")

    # Apply the same JPEG degradation used
    # in our experimental evaluation.
    compressed = degrade(
        original,
        "jpeg",
        int(quality)
    )

    rows = []
    errors = []

    with LOCK:

        for name in MODELS:

            if name not in selected:
                continue

            try:

                original_score, compressed_score = scores(
                    name,
                    [original, compressed]
                )

                rows.append((
                    name,
                    original_score,
                    compressed_score
                ))

            except Exception as exc:

                errors.append(
                    f"{name}: {exc}"
                )

    status = (
        f"Device: {DEVICE} | "
        f"JPEG quality: {int(quality)} | "
        f"Evaluated {len(rows)}/{len(selected)} detectors."
    )

    if errors:

        status += (
            "\nErrors:\n"
            + "\n".join(errors)
        )

    results_html = (
        render_results(rows)
        if rows
        else "<p>No successful predictions.</p>"
    )

    return compressed, results_html, status


# ============================================================
# 13. Simple Gradio theme
# ============================================================

theme = gr.themes.Base(
    primary_hue="blue",
    secondary_hue="gray",
    neutral_hue="gray",
    radius_size="sm",
    font=["Arial", "sans-serif"]
)


# ============================================================
# 14. Gradio user interface
# ============================================================

with gr.Blocks(
    title="Spot the Fake",
    theme=theme
) as app:

    gr.Markdown(
        """
        # Spot the Fake

        AI-generated image detection using
        machine learning and deep learning.

        Models trained on the GenImage
        Stable Diffusion 1.4 subset.
        """
    )

    # Original and compressed images
    with gr.Row():

        image = gr.Image(
            type="pil",
            label="Original image",
            image_mode="RGB",
            height=320
        )

        processed = gr.Image(
            type="pil",
            label="JPEG-compressed image",
            interactive=False,
            format="png",
            height=320
        )

    # Model selection and JPEG quality
    with gr.Row():

        selected = gr.CheckboxGroup(
            choices=list(MODELS),
            value=list(MODELS),
            label="Select detectors",
            scale=3
        )

        quality = gr.Slider(
            minimum=10,
            maximum=100,
            value=75,
            step=5,
            label=(
                "JPEG quality "
                "(lower = stronger compression)"
            ),
            scale=2
        )

    # Analyze button
    button = gr.Button(
        "Analyze Image",
        variant="primary"
    )

    # Prediction results
    results = gr.HTML(
        """
        <p>
            Upload an image, select the detectors
            and click Analyze Image.
        </p>
        """
    )

    # Execution status
    status = gr.Textbox(
        label="Execution status",
        interactive=False,
        lines=1
    )

    # Connect interface to inference function
    button.click(
        fn=analyze,
        inputs=[
            image,
            quality,
            selected
        ],
        outputs=[
            processed,
            results,
            status
        ]
    )


# ============================================================
# 15. Launch application
# ============================================================

if __name__ == "__main__":

    app.queue().launch(
        server_name="127.0.0.1",
        share=False
    )
