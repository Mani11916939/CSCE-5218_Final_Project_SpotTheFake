
import argparse

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


def analyze(root):

    root = Path(root)

    out = root / "final_analysis"
    out.mkdir(parents=True, exist_ok=True)

    plots = out / "plots"
    plots.mkdir(exist_ok=True)

    frames = []

    baseline_file = root / "all_runs.csv"

    if baseline_file.exists():

        frames.append(
            pd.read_csv(baseline_file)
        )

    for path in (root / "genimage").rglob("metrics.csv"):

        frames.append(
            pd.read_csv(path)
        )

    for path in (root / "robustness").rglob("metric_*.csv"):

        frames.append(
            pd.read_csv(path)
        )

    results = pd.concat(
        frames,
        ignore_index=True
    )

    results["level"] = results["level"].fillna(0)

    results = results.drop_duplicates(
        subset=[
            "model",
            "seed",
            "generator",
            "condition",
            "level"
        ],
        keep="last"
    )

    results.to_csv(
        out / "complete_experiment_results.csv",
        index=False
    )

    metric_columns = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "auroc"
    ]

    # --------------------------------------
    # Mean and standard deviation across seeds
    # --------------------------------------

    summary = results.groupby(
        [
            "model",
            "generator",
            "condition",
            "level"
        ]
    )[metric_columns].agg(
        ["mean", "std", "count"]
    )

    summary.columns = [
        "_".join(c)
        for c in summary.columns
    ]

    summary.reset_index().to_csv(
        out / "multi_seed_summary.csv",
        index=False
    )

    # --------------------------------------
    # Seen and unseen performance
    # --------------------------------------

    gap_rows = []

    keys = [
        "model",
        "seed",
        "condition",
        "level"
    ]

    for key, group in results.groupby(keys):

        seen = group[
            group["generator"] == "sd14"
        ]

        unseen = group[
            group["generator"].isin(
                ["midjourney", "biggan", "adm"]
            )
        ]

        if len(seen) != 1 or len(unseen) != 3:

            continue

        row = dict(zip(keys, key))

        for metric in metric_columns:

            row[f"seen_{metric}"] = (
                seen[metric].iloc[0]
            )

            row[f"unseen_{metric}"] = (
                unseen[metric].mean()
            )

        row["generalization_gap_pp"] = (
            row["seen_accuracy"]
            - row["unseen_accuracy"]
        ) * 100

        gap_rows.append(row)

    gaps = pd.DataFrame(gap_rows)

    gaps.to_csv(
        out / "generalization_summary.csv",
        index=False
    )

    if gaps.empty:

        return

    clean = gaps[
        gaps["condition"] == "clean"
    ]

    clean.groupby("model")[
        [
            "seen_accuracy",
            "unseen_accuracy",
            "unseen_auroc",
            "unseen_f1",
            "generalization_gap_pp"
        ]
    ].agg(
        ["mean", "std", "count"]
    ).to_csv(
        out / "clean_multi_seed_comparison.csv"
    )

    # --------------------------------------
    # Robustness curves
    # --------------------------------------

    seed42 = gaps[
        gaps["seed"] == 42
    ]

    baseline_models = [
        "majority",
        "svm",
        "cnn",
        "resnet",
        "clip_cached"
    ]

    conditions = {
        "jpeg": [75, 50, 25, 10],
        "blur": [0.5, 1, 2, 3],
        "resize": [0.75, 0.5, 0.25],
        "screenshot": [50]
    }

    for condition, levels in conditions.items():

        for metric in [
            "seen_accuracy",
            "unseen_accuracy",
            "unseen_auroc",
            "unseen_f1"
        ]:

            plt.figure(figsize=(10, 6))

            labels = ["Clean"] + [
                str(x) for x in levels
            ]

            for model in baseline_models:

                subset = seed42[
                    seed42["model"] == model
                ]

                clean_value = subset[
                    subset["condition"] == "clean"
                ][metric]

                if clean_value.empty:

                    continue

                values = [clean_value.iloc[0]]

                for level in levels:

                    selected = subset[
                        (subset["condition"] == condition)
                        & (subset["level"] == level)
                    ][metric]

                    values.append(
                        selected.iloc[0]
                        if len(selected)
                        else np.nan
                    )

                plt.plot(
                    labels,
                    values,
                    marker="o",
                    label=model
                )

            plt.axhline(
                0.5,
                linestyle="--",
                color="gray",
                alpha=0.5
            )

            plt.title(
                f"{condition.upper()} — {metric}"
            )

            plt.xlabel("Degradation level")
            plt.ylabel(metric)
            plt.ylim(0, 1.05)
            plt.legend()
            plt.grid(alpha=0.3)
            plt.tight_layout()

            plt.savefig(
                plots / f"{condition}_{metric}.png",
                dpi=200
            )

            plt.close()

    # --------------------------------------
    # ResNet ablation comparison
    # --------------------------------------

    ablation_models = [
        "resnet",
        "resnet_random",
        "resnet_frozen",
        "resnet_aug",
        "resnet_format"
    ]

    ablations = seed42[
        seed42["model"].isin(ablation_models)
    ]

    ablations.to_csv(
        out / "resnet_ablation_results.csv",
        index=False
    )

    ablation_clean = ablations[
        ablations["condition"] == "clean"
    ].set_index("model")

    if not ablation_clean.empty:

        ax = ablation_clean[
            ["seen_accuracy", "unseen_accuracy"]
        ].plot(
            kind="bar",
            figsize=(11, 6)
        )

        ax.set_ylabel("Accuracy")
        ax.set_ylim(0, 1.05)

        plt.title("ResNet Controlled Ablations")
        plt.xticks(rotation=20)
        plt.tight_layout()

        plt.savefig(
            plots / "resnet_ablations.png",
            dpi=200
        )

        plt.close()

    # --------------------------------------
    # Compression-aware training comparison
    # --------------------------------------

    comparison = seed42[
        seed42["model"].isin(
            ["resnet", "resnet_aug"]
        )
        & (
            (seed42["condition"] == "clean")
            | (
                (seed42["condition"] == "jpeg")
                & seed42["level"].isin(
                    [75, 50, 25, 10]
                )
            )
        )
    ]

    comparison.to_csv(
        out / "compression_aware_training.csv",
        index=False
    )

    for metric in [
        "seen_accuracy",
        "unseen_accuracy",
        "unseen_auroc"
    ]:

        plt.figure(figsize=(9, 5))

        for model in ["resnet", "resnet_aug"]:

            group = comparison[
                comparison["model"] == model
            ]

            values = []

            for kind, level in [
                ("clean", 0),
                ("jpeg", 75),
                ("jpeg", 50),
                ("jpeg", 25),
                ("jpeg", 10)
            ]:

                selected = group[
                    (group["condition"] == kind)
                    & (group["level"] == level)
                ][metric]

                values.append(
                    selected.iloc[0]
                    if len(selected)
                    else np.nan
                )

            plt.plot(
                ["Clean", "75", "50", "25", "10"],
                values,
                marker="o",
                label=model
            )

        plt.title(
            f"Compression-Aware Training — {metric}"
        )

        plt.xlabel("JPEG quality")
        plt.ylabel(metric)
        plt.ylim(0, 1.05)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            plots / f"augmentation_{metric}.png",
            dpi=200
        )

        plt.close()

    # --------------------------------------
    # Format-standardization experiment
    # --------------------------------------

    results[
        (results["seed"] == 42)
        & (
            (results["condition"] == "clean")
            | (
                (results["condition"] == "jpeg")
                & (results["level"] == 95)
            )
        )
    ].to_csv(
        out / "format_standardization.csv",
        index=False
    )

    print(
        "Aggregated evaluation records:",
        len(results)
    )

    print("Analysis saved:", out)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        required=True
    )

    args = parser.parse_args()

    analyze(args.output)
