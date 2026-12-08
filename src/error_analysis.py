
import argparse

from pathlib import Path

import numpy as np
import pandas as pd

import torch

from PIL import Image

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from models import build, degrade


def analyze(root, manifest):

    root = Path(root)

    df = pd.read_csv(manifest)

    out = root / "error_analysis"
    out.mkdir(parents=True, exist_ok=True)

    lookup = df.set_index("relative_path")["path"]

    error_frames = []

    for model in ["cnn", "resnet", "clip_cached"]:

        for generator in [
            "sd14",
            "midjourney",
            "biggan",
            "adm"
        ]:

            directory = (
                root / "genimage" / model / "42"
            )

            candidates = [
                directory / f"pred_{generator}_clean_0.csv",
                directory / f"pred_{generator}_clean.csv"
            ]

            clean_file = next(
                (p for p in candidates if p.exists()),
                None
            )

            if clean_file is None:

                continue

            clean = pd.read_csv(clean_file)

            clean["model"] = model
            clean["condition"] = "clean"

            clean["error_type"] = np.select(
                [
                    (clean["label"] == 0)
                    & (clean["prediction"] == 1),

                    (clean["label"] == 1)
                    & (clean["prediction"] == 0)
                ],
                ["false_positive", "false_negative"],
                default="correct"
            )

            clean["confidence"] = np.maximum(
                clean["probability"],
                1 - clean["probability"]
            )

            errors = clean[
                clean["error_type"] != "correct"
            ].sort_values(
                "confidence",
                ascending=False
            )

            selected = errors.groupby(
                "error_type",
                group_keys=False
            ).head(5)

            error_frames.append(selected)

            q10_file = (
                root / "robustness"
                / model / "42"
                / f"pred_{generator}_jpeg_10.csv"
            )

            if q10_file.exists():

                compressed = pd.read_csv(q10_file)

                paired = clean.merge(
                    compressed[
                        [
                            "relative_path",
                            "probability",
                            "prediction"
                        ]
                    ],
                    on="relative_path",
                    suffixes=("_clean", "_q10"),
                    validate="one_to_one"
                )

                paired["probability_change"] = (
                    paired["probability_q10"]
                    - paired["probability_clean"]
                )

                paired["correct_to_wrong"] = (
                    (
                        paired["prediction_clean"]
                        == paired["label"]
                    )
                    & (
                        paired["prediction_q10"]
                        != paired["label"]
                    )
                )

                paired["wrong_to_correct"] = (
                    (
                        paired["prediction_clean"]
                        != paired["label"]
                    )
                    & (
                        paired["prediction_q10"]
                        == paired["label"]
                    )
                )

                paired.to_csv(
                    out / (
                        f"{model}_{generator}_compression_errors.csv"
                    ),
                    index=False
                )

                plt.figure(figsize=(8, 5))

                for label in [0, 1]:

                    subset = paired[
                        paired["label"] == label
                    ]

                    plt.hist(
                        subset["probability_change"],
                        bins=40,
                        alpha=0.6,
                        label="Real" if label == 0 else "Fake"
                    )

                plt.title(
                    f"{model} — {generator} — Confidence Shift"
                )

                plt.xlabel(
                    "Fake probability at Q10 minus clean"
                )

                plt.ylabel("Images")
                plt.legend()
                plt.tight_layout()

                plt.savefig(
                    out / f"{model}_{generator}_confidence.png",
                    dpi=180
                )

                plt.close()

    if not error_frames:

        return

    errors = pd.concat(
        error_frames,
        ignore_index=True
    )

    errors.to_csv(
        out / "confident_errors.csv",
        index=False
    )

    # --------------------------------------
    # Grad-CAM for CNN and ResNet
    # --------------------------------------

    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image

    class BinaryTarget:

        def __init__(self, label):

            self.label = int(label)

        def __call__(self, output):

            score = output.reshape(-1)[0]

            return score if self.label == 1 else -score

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    for name in ["cnn", "resnet"]:

        architecture = (
            "cnn" if name == "cnn"
            else "resnet_random"
        )

        model, _, transform = build(
            architecture,
            size=224
        )

        model.load_state_dict(
            torch.load(
                root / "genimage" / name / "42" / "best.pt",
                map_location="cpu",
                weights_only=True
            )
        )

        model = model.to(device).eval()

        if name == "resnet":

            target_layer = model.layer4[-1]

        else:

            target_layer = [
                layer
                for layer in model.features
                if isinstance(layer, torch.nn.Conv2d)
            ][-1]

        subset = errors[
            errors["model"] == name
        ].groupby(
            ["generator", "error_type"],
            group_keys=False
        ).head(1)

        for index, row in subset.iterrows():

            path = lookup.loc[
                row["relative_path"]
            ]

            with Image.open(path) as image:

                original = image.convert("RGB")

            fig, axes = plt.subplots(
                2, 2,
                figsize=(8, 8)
            )

            for column, condition in enumerate(
                ["clean", "jpeg"]
            ):

                image = degrade(
                    original.copy(),
                    condition,
                    10 if condition == "jpeg" else 0
                )

                tensor = transform(
                    image
                ).unsqueeze(0).to(device)

                with torch.no_grad():

                    probability = (
                        model(tensor)
                        .reshape(-1)
                        .sigmoid()
                        .item()
                    )

                predicted = int(probability >= 0.5)

                with GradCAM(
                    model=model,
                    target_layers=[target_layer]
                ) as cam:

                    grayscale = cam(
                        input_tensor=tensor,
                        targets=[BinaryTarget(predicted)]
                    )[0]

                rgb = np.asarray(
                    image.resize((224, 224)),
                    dtype=np.float32
                ) / 255.0

                overlay = show_cam_on_image(
                    rgb,
                    grayscale,
                    use_rgb=True
                )

                axes[0, column].imshow(rgb)

                axes[0, column].set_title(
                    f"{condition}: p(fake)={probability:.3f}"
                )

                axes[1, column].imshow(overlay)

                axes[1, column].set_title(
                    f"Grad-CAM: predicted={predicted}"
                )

            for ax in axes.ravel():

                ax.axis("off")

            fig.suptitle(
                f"{name} | {row['generator']} | "
                f"{row['error_type']} | "
                f"actual={row['label']}"
            )

            plt.tight_layout()

            plt.savefig(
                out / (
                    f"gradcam_{name}_{row['generator']}_"
                    f"{row['error_type']}_{index}.png"
                ),
                dpi=180
            )

            plt.close()

        del model

        torch.cuda.empty_cache()

    print("Error analysis completed.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest", required=True)

    args = parser.parse_args()

    analyze(
        args.output,
        args.manifest
    )
