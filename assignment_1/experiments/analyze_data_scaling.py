"""
Post-hoc analysis of a completed data_scaling.py sweep (Core Component 3).

Loads the sweep's summary.json plus each individual run's result.json
(which train.py already writes, including the full per-epoch history), and
produces the tables/plots the report needs.

Usage:
    python -m assignment_1.experiments.analyze_data_scaling \\
        --summary assignment_1/experiments/outputs/data_scaling/summary.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")


def load_summary(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_run_result(output_directory):
    result_path = Path(output_directory) / "result.json"
    if not result_path.exists():
        return None
    with open(result_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_dataframe(summary):
    df = pd.DataFrame(summary["runs"])
    if "status" in df.columns:
        n_failed = int((df["status"] == "failed").sum())
        if n_failed:
            print(f"WARNING: {n_failed} run(s) failed and are excluded from the analysis.")
        df = df[df["status"] != "failed"].copy()
    df["data_fraction_pct"] = df["data_fraction"] * 100
    return df.sort_values(["sampling_mode", "data_fraction"]).reset_index(drop=True)


def plot_accuracy_vs_fraction(df, out_dir):
    plt.figure(figsize=(6.5, 4.5))
    sns.lineplot(data=df, x="data_fraction_pct", y="best_validation_accuracy",
                 hue="sampling_mode", marker="o")
    plt.xlabel("Training data used (%)")
    plt.ylabel("Best validation accuracy")
    plt.title("Core Component 3: Accuracy vs. Training Data Fraction")
    plt.tight_layout()
    plt.savefig(out_dir / "accuracy_vs_fraction.png", dpi=150)
    plt.close()


def plot_test_accuracy_vs_fraction(df, out_dir):
    if "test_accuracy" not in df.columns or df["test_accuracy"].isna().all():
        return
    plt.figure(figsize=(6.5, 4.5))
    sns.lineplot(data=df, x="data_fraction_pct", y="test_accuracy",
                 hue="sampling_mode", marker="o")
    plt.xlabel("Training data used (%)")
    plt.ylabel("Test accuracy")
    plt.title("Test Accuracy vs. Training Data Fraction")
    plt.tight_layout()
    plt.savefig(out_dir / "test_accuracy_vs_fraction.png", dpi=150)
    plt.close()


def plot_training_time_vs_fraction(df, out_dir):
    plt.figure(figsize=(6.5, 4.5))
    sns.lineplot(data=df, x="data_fraction_pct", y="total_training_time_seconds",
                 hue="sampling_mode", marker="o")
    plt.xlabel("Training data used (%)")
    plt.ylabel("Total training time (s)")
    plt.title("Training Time vs. Training Data Fraction")
    plt.tight_layout()
    plt.savefig(out_dir / "train_time_vs_fraction.png", dpi=150)
    plt.close()


def plot_training_curves(df, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    plotted = 0
    for _, row in df.iterrows():
        result = load_run_result(row["output_directory"])
        if not result or not result.get("history"):
            continue
        history = result["history"]
        val_loss = history.get("val_loss", [])
        val_acc = history.get("val_accuracy", [])
        epochs = history.get("epoch", [])
        # some epochs may have val_loss=None if no val split; skip those points
        pts = [(e, l, a) for e, l, a in zip(epochs, val_loss, val_acc) if l is not None]
        if not pts:
            continue
        es, ls, accs = zip(*pts)
        label = f"{row['sampling_mode']}-{int(row['data_fraction_pct'])}%"
        axes[0].plot(es, ls, label=label, alpha=0.85)
        axes[1].plot(es, accs, label=label, alpha=0.85)
        plotted += 1
    if plotted == 0:
        plt.close()
        return
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("val loss"); axes[0].set_title("Validation loss")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("val accuracy"); axes[1].set_title("Validation accuracy")
    axes[1].legend(fontsize=7, ncol=2, loc="lower right")
    plt.tight_layout()
    plt.savefig(out_dir / "training_curves.png", dpi=150)
    plt.close()


def fit_scaling_law(df, out_dir):
    """
    Fits error ~ a * N^(-b) on the uniform-sampling runs (log-log linear fit),
    a standard empirical-scaling-law diagnostic. Negative-sloped, small |b|
    means slow, still-improving returns; large |b| means fast saturation.
    """
    uni = df[df["sampling_mode"] == "uniform"].dropna(subset=["train_images", "best_validation_accuracy"])
    uni = uni.sort_values("train_images")
    if len(uni) < 2:
        print("Not enough uniform-sampling runs to fit a scaling law (need >= 2).")
        return None

    N = uni["train_images"].to_numpy(dtype=np.float64)
    err = 1.0 - uni["best_validation_accuracy"].to_numpy(dtype=np.float64)
    err = np.clip(err, 1e-4, None)  # avoid log(0) for a perfectly-fit run

    logN, logE = np.log(N), np.log(err)
    b, loga = np.polyfit(logN, logE, 1)
    a = np.exp(loga)

    plt.figure(figsize=(6, 4.5))
    plt.scatter(logN, logE, label="observed (uniform sampling)")
    plt.plot(logN, b * logN + loga, "r--", label=f"fit: err \u2248 {a:.3f} \u00b7 N^({b:.3f})")
    plt.xlabel("log(#training samples)")
    plt.ylabel("log(1 \u2212 best val accuracy)")
    plt.title("Empirical Scaling Law Fit (Core Component 3)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "scaling_law_fit.png", dpi=150)
    plt.close()

    fit = {
        "power_law_exponent": float(b),
        "power_law_coefficient": float(a),
        "interpretation": (
            "error ~= a * N^(-b). Larger |b| (more negative exponent) means "
            "accuracy gains saturate faster as data grows (diminishing returns); "
            "small |b| means the model is still in a data-hungry regime."
        ),
    }
    with open(out_dir / "scaling_law_fit.json", "w") as f:
        json.dump(fit, f, indent=2)
    return fit


def sampling_comparison_table(df, out_dir):
    """Uniform vs. random (non-uniform) accuracy at each matched data fraction --
    the direct comparison the assignment asks for."""
    pivot = df.pivot_table(index="data_fraction_pct", columns="sampling_mode",
                            values="best_validation_accuracy")
    if {"uniform", "random"}.issubset(pivot.columns):
        pivot["uniform_minus_random"] = pivot["uniform"] - pivot["random"]
    pivot.to_csv(out_dir / "sampling_mode_comparison.csv")
    return pivot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True,
                         help="path to summary.json produced by experiments/data_scaling.py")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    summary = load_summary(args.summary)
    out_dir = args.out_dir or args.summary.parent / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = build_dataframe(summary)
    df.to_csv(out_dir / "data_scaling_results.csv", index=False)

    plot_accuracy_vs_fraction(df, out_dir)
    plot_test_accuracy_vs_fraction(df, out_dir)
    plot_training_time_vs_fraction(df, out_dir)
    plot_training_curves(df, out_dir)
    fit = fit_scaling_law(df, out_dir)
    comparison = sampling_comparison_table(df, out_dir)

    print(f"Saved analysis to {out_dir}")
    print("\nSummary table:")
    print(df[["run_id", "data_fraction", "sampling_mode", "train_images",
              "best_validation_accuracy", "test_accuracy", "total_training_time_seconds"]]
          .to_string(index=False))
    print("\nUniform vs. random sampling, accuracy per data fraction:")
    print(comparison.to_string())
    if fit:
        print(f"\nScaling-law fit: error \u2248 {fit['power_law_coefficient']:.4f} "
              f"* N^({fit['power_law_exponent']:.4f})")


if __name__ == "__main__":
    main()
