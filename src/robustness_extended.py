
import argparse
import gc
import json
import time
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader

from PIL import Image

import joblib

from tqdm.auto import tqdm

from models import build, degrade, features
from run import Images, predict, metrics, seed_all


JPEG_CONDITIONS = [
    ("jpeg", 75),
    ("jpeg", 50),
    ("jpeg", 25),
    ("jpeg", 10)
]

OTHER_CONDITIONS = [
    ("blur", 0.5),
    ("blur", 1),
    ("blur", 2),
    ("blur", 3),
    ("resize", 0.75),
    ("resize", 0.5),
    ("resize", 0.25),
    ("screenshot", 50)
]


class CLIPClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.classifier = nn.Linear(512, 1)

    def forward(self, x):

        return self.classifier(x).squeeze(-1)


def atomic_csv(frame, destination):

    temporary = destination.with_suffix(".tmp")

    frame.to_csv(temporary, index=False)

    temporary.replace(destination)


def file_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):

            digest.update(block)

    return digest.hexdigest()


def evaluate(args):

    seed_all(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    df = pd.read_csv(args.manifest)

    train_df = df[df["split"] == "train"]

    test_df = df[
        df["split"] == "test"
    ].reset_index(drop=True)

    if args.generator != "all":

        test_df = test_df[
            test_df["generator"] == args.generator
        ].reset_index(drop=True)

    model_dir = (
        Path(args.output)
        / "genimage"
        / args.model
        / str(args.seed)
    )

    result_dir = (
        Path(args.output)
        / "robustness"
        / args.model
        / str(args.seed)
    )

    result_dir.mkdir(parents=True, exist_ok=True)

    if args.suite == "jpeg":

        conditions = JPEG_CONDITIONS

    elif args.suite == "format":
        conditions = [("jpeg", 95)]

    elif args.suite == "other":

        conditions = OTHER_CONDITIONS

    elif args.suite == "clean":

        conditions = [("clean", 0)]

    else:

        conditions = JPEG_CONDITIONS + OTHER_CONDITIONS

    model = None
    encoder = None
    classifier = None
    checkpoint = None

    # ----------------------------------------
    # Load existing trained model
    # ----------------------------------------

    if args.model == "majority":

        majority = int(train_df["label"].mean() > 0.5)

    elif args.model == "svm":

        checkpoint = model_dir / "model.joblib"

        classifier = joblib.load(checkpoint)

        assert list(classifier.classes_) == [0, 1]

    elif args.model in [
        "cnn", "resnet", "resnet_aug",
        "resnet_random", "resnet_frozen",
        "resnet_format"
    ]:

        checkpoint = model_dir / "best.pt"

        # Avoid downloading pretrained ResNet weights.
        # The complete trained checkpoint is loaded below.
        architecture = (
            "cnn"
            if args.model == "cnn"
            else "resnet_frozen"
            if args.model == "resnet_frozen"
            else "resnet_random"
        )

        model, _, transform = build(
            architecture,
            size=224
        )

        model.load_state_dict(
            torch.load(
                checkpoint,
                map_location="cpu",
                weights_only=True
            ),
            strict=True
        )

        model = model.to(device)
        model.eval()

    elif args.model == "clip_cached":

        import open_clip

        checkpoint = model_dir / "best.pt"

        encoder, _, transform = (
            open_clip.create_model_and_transforms(
                "ViT-B-16",
                pretrained="openai"
            )
        )

        encoder = encoder.to(device)
        encoder.requires_grad_(False)
        encoder.eval()

        model = CLIPClassifier().to(device)

        model.load_state_dict(
            torch.load(
                checkpoint,
                map_location=device,
                weights_only=True
            ),
            strict=True
        )

        model.eval()

    checkpoint_hash = (
        file_hash(checkpoint)
        if checkpoint is not None
        else f"majority-{majority}"
    )

    print("Model:", args.model, flush=True)
    print("Device:", device, flush=True)
    print("Checkpoint:", checkpoint, flush=True)
    print("Conditions:", conditions, flush=True)

    # ----------------------------------------
    # Prediction function
    # ----------------------------------------

    def infer(frame, kind, level):

        if args.model == "majority":

            return np.full(
                len(frame),
                majority,
                dtype=float
            )

        if args.model == "svm":

            probabilities = []

            # Process features in blocks to limit memory use.
            for start in tqdm(
                range(0, len(frame), 256),
                desc="SVM features"
            ):

                block = frame.iloc[start:start + 256]

                rows = []

                for path in block["path"]:

                    with Image.open(path) as image:

                        image = image.convert("RGB")

                    image = degrade(
                        image,
                        kind,
                        level
                    )

                    rows.append(
                        features(image, 224)
                    )

                x = np.stack(rows)

                probabilities.extend(
                    classifier.predict_proba(x)[:, 1]
                )

            return np.asarray(probabilities)

        dataset = Images(
            frame,
            transform,
            kind=kind,
            level=level,
            augment=False
        )

        loader = DataLoader(
            dataset,
            batch_size=args.batch,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=torch.cuda.is_available()
        )

        if args.model in [
        "cnn", "resnet", "resnet_aug",
        "resnet_random", "resnet_frozen",
        "resnet_format"
    ]:

            return predict(
                model,
                tqdm(loader, desc="Inference"),
                device
            )

        probabilities = []

        # Match the cached CLIP baseline:
        # OpenCLIP preprocessing, mixed precision,
        # L2 normalization and float32 classifier.
        with torch.inference_mode():

            for images, labels in tqdm(
                loader,
                desc="CLIP inference"
            ):

                images = images.to(
                    device,
                    non_blocking=True
                )

                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=device.type == "cuda"
                ):

                    embeddings = encoder.encode_image(
                        images
                    )

                embeddings = F.normalize(
                    embeddings.float(),
                    dim=-1
                )

                logits = model(embeddings)

                probabilities.extend(
                    logits.sigmoid().cpu().tolist()
                )

        return np.asarray(probabilities)

    # ----------------------------------------
    # Resumable evaluation
    # ----------------------------------------

    for kind, level in conditions:

        for generator, frame in test_df.groupby(
            "generator",
            sort=False
        ):

            frame = frame.reset_index(drop=True)

            name = f"{generator}_{kind}_{level}"

            prediction_file = (
                result_dir / f"pred_{name}.csv"
            )

            metric_file = (
                result_dir / f"metric_{name}.csv"
            )

            manifest_hash = hashlib.sha256(
                frame[
                    ["relative_path", "hash", "label"]
                ].to_csv(index=False).encode()
            ).hexdigest()

            signature = hashlib.sha256(
                (
                    checkpoint_hash
                    + manifest_hash
                    + args.model
                    + kind
                    + str(level)
                    + "robustness-v1"
                ).encode()
            ).hexdigest()

            if (
                prediction_file.exists()
                and metric_file.exists()
            ):

                try:

                    old_metrics = pd.read_csv(
                        metric_file
                    )

                    old_predictions = pd.read_csv(
                        prediction_file
                    )

                    valid = (
                        len(old_metrics) == 1
                        and len(old_predictions) == len(frame)
                        and old_metrics.iloc[0]["signature"]
                        == signature
                        and old_predictions["hash"].tolist()
                        == frame["hash"].tolist()
                        and np.array_equal(
                            old_predictions["label"].to_numpy(),
                            frame["label"].to_numpy()
                        )
                        and np.isfinite(
                            old_predictions["probability"]
                        ).all()
                    )

                    if valid:

                        print(
                            "Already completed:",
                            name,
                            flush=True
                        )

                        continue

                except Exception:

                    print(
                        "Invalid previous result. Recomputing:",
                        name,
                        flush=True
                    )

            print("\n" + "=" * 65, flush=True)
            print("Model:", args.model, flush=True)
            print("Generator:", generator, flush=True)
            print("Condition:", kind, level, flush=True)
            print("Images:", len(frame), flush=True)
            print("=" * 65, flush=True)

            started = time.time()

            probabilities = infer(
                frame,
                kind,
                level
            )

            assert len(probabilities) == len(frame)

            assert np.isfinite(probabilities).all()

            assert (
                (probabilities >= 0)
                & (probabilities <= 1)
            ).all()

            predictions = (
                probabilities >= 0.5
            ).astype(int)

            row = {
                "dataset": "genimage",
                "model": args.model,
                "seed": args.seed,
                "augment": args.model == "resnet_aug",
                "generator": generator,
                "condition": kind,
                "level": level,
                "n": len(frame),
                **metrics(
                    frame["label"],
                    probabilities
                ),
                "evaluation_seconds": (
                    time.time() - started
                ),
                "signature": signature
            }

            prediction_frame = frame[
                [
                    "relative_path",
                    "hash",
                    "generator",
                    "label"
                ]
            ].copy()

            prediction_frame["probability"] = (
                probabilities
            )

            prediction_frame["prediction"] = (
                predictions
            )

            prediction_frame["correct"] = (
                predictions
                == frame["label"].to_numpy()
            )

            atomic_csv(
                prediction_frame,
                prediction_file
            )

            atomic_csv(
                pd.DataFrame([row]),
                metric_file
            )

            print(
                json.dumps(row, indent=2),
                flush=True
            )

            gc.collect()

    # Combine all completed conditions for this model.
    metric_files = sorted(
        result_dir.glob("metric_*.csv")
    )

    if metric_files:

        result = pd.concat(
            [
                pd.read_csv(path)
                for path in metric_files
            ],
            ignore_index=True
        )

        atomic_csv(
            result,
            result_dir / "metrics.csv"
        )

    print(
        "\nCompleted:", args.model,
        flush=True
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--manifest",
        required=True
    )

    parser.add_argument(
        "--output",
        required=True
    )

    parser.add_argument(
        "--model",
        required=True,
        choices=[
            "majority",
            "svm",
            "cnn",
            "resnet",
            "clip_cached",
            "resnet_aug",
            "resnet_random",
            "resnet_frozen",
            "resnet_format"
        ]
    )

    parser.add_argument(
        "--suite",
        choices=["jpeg", "other", "all", "clean", "format"],
        default="jpeg"
    )

    parser.add_argument(
        "--generator",
        choices=[
            "all",
            "sd14",
            "midjourney",
            "biggan",
            "adm"
        ],
        default="all"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=32
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=0
    )

    evaluate(parser.parse_args())
