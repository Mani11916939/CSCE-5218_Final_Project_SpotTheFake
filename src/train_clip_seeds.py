
import argparse
import hashlib
import json
import time

from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from run import seed_all, metrics


class CLIPClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.classifier = nn.Linear(512, 1)

    def forward(self, x):

        return self.classifier(x).squeeze(-1)


def train(args):

    seed_all(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    root = Path(args.output)

    df = pd.read_csv(args.manifest)

    identity = df[
        [
            "relative_path",
            "hash",
            "label",
            "split",
            "generator"
        ]
    ].to_csv(index=False).encode()

    cache_config = (
        b"ViT-B-16|openai|eval|normalized|fp16-v1"
    )

    manifest_id = hashlib.sha256(
        identity + cache_config
    ).hexdigest()[:16]

    cache = root / "clip_cache"

    data = {}

    for split in ["train", "val", "test"]:

        frame = df[
            df["split"] == split
        ].reset_index(drop=True)

        payload = torch.load(
            cache / f"{manifest_id}_{split}.pt",
            map_location="cpu",
            weights_only=True
        )

        assert payload["features"].shape == (
            len(frame), 512
        )

        assert payload["hashes"] == frame["hash"].tolist()

        assert np.array_equal(
            payload["labels"].numpy(),
            frame["label"].to_numpy()
        )

        assert torch.isfinite(
            payload["features"]
        ).all()

        data[split] = (
            payload["features"].clone(),
            payload["labels"].clone()
        )

    out = (
        root / "genimage"
        / "clip_cached"
        / str(args.seed)
    )

    out.mkdir(parents=True, exist_ok=True)

    if (
        (out / "training_complete.json").exists()
        and (out / "best.pt").exists()
        and (out / "metrics.csv").exists()
    ):

        print("Already completed.")
        return

    model = CLIPClassifier().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr
    )

    criterion = nn.BCEWithLogitsLoss()

    train_loader = DataLoader(
        TensorDataset(*data["train"]),
        batch_size=args.batch,
        shuffle=True,
        generator=torch.Generator().manual_seed(
            args.seed
        )
    )

    val_loader = DataLoader(
        TensorDataset(*data["val"]),
        batch_size=256,
        shuffle=False
    )

    history = []

    best_accuracy = -1
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):

        model.train()

        loss_sum = 0
        correct = 0
        total = 0

        for x, y in train_loader:

            x = x.to(device)
            y = y.float().to(device)

            optimizer.zero_grad()

            logits = model(x)

            loss = criterion(logits, y)

            loss.backward()

            optimizer.step()

            loss_sum += loss.item() * len(y)

            correct += (
                (logits.sigmoid() >= 0.5)
                == y.bool()
            ).sum().item()

            total += len(y)

        model.eval()

        val_loss = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for x, y in val_loader:

                x = x.to(device)
                y = y.float().to(device)

                logits = model(x)

                val_loss += (
                    criterion(logits, y).item()
                    * len(y)
                )

                val_correct += (
                    (logits.sigmoid() >= 0.5)
                    == y.bool()
                ).sum().item()

                val_total += len(y)

        val_accuracy = val_correct / val_total

        row = {
            "epoch": epoch,
            "loss": loss_sum / total,
            "train_accuracy": correct / total,
            "val_loss": val_loss / val_total,
            "val_accuracy": val_accuracy
        }

        history.append(row)

        pd.DataFrame(history).to_csv(
            out / "history.csv",
            index=False
        )

        if val_accuracy > best_accuracy:

            best_accuracy = val_accuracy
            best_epoch = epoch

            torch.save(
                model.state_dict(),
                out / "best.pt"
            )

        print(row, flush=True)

    model.load_state_dict(
        torch.load(
            out / "best.pt",
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    test_loader = DataLoader(
        TensorDataset(*data["test"]),
        batch_size=512,
        shuffle=False
    )

    probabilities = []

    with torch.no_grad():

        for x, y in test_loader:

            probabilities.extend(
                model(
                    x.to(device)
                ).sigmoid().cpu().tolist()
            )

    test = df[
        df["split"] == "test"
    ].reset_index(drop=True).copy()

    test["probability"] = probabilities

    test["prediction"] = (
        test["probability"] >= 0.5
    ).astype(int)

    rows = []

    for generator, group in test.groupby("generator"):

        row = {
            "dataset": "genimage",
            "model": "clip_cached",
            "seed": args.seed,
            "generator": generator,
            "condition": "clean",
            "level": 0,
            "n": len(group),
            **metrics(
                group["label"],
                group["probability"]
            )
        }

        rows.append(row)

        group.to_csv(
            out / f"pred_{generator}_clean.csv",
            index=False
        )

        print(row, flush=True)

    pd.DataFrame(rows).to_csv(
        out / "metrics.csv",
        index=False
    )

    config = {
        "seed": args.seed,
        "epochs": args.epochs,
        "batch": args.batch,
        "lr": args.lr,
        "manifest_id": manifest_id,
        "encoder": "ViT-B-16",
        "pretrained": "openai",
        "best_epoch": best_epoch,
        "best_val_accuracy": best_accuracy,
        "trainable_parameters": 513
    }

    (out / "config.json").write_text(
        json.dumps(config, indent=4)
    )

    (out / "training_complete.json").write_text(
        json.dumps(config, indent=4)
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.0001)

    train(parser.parse_args())
