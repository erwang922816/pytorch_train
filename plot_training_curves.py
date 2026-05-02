import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


EXPERIMENTS = {
    "ResNet50": "sop_resnet50_baseline",
    "ResNet50 + SE": "sop_resnet50_se",
    "ResNet50 + CBAM": "sop_resnet50_cbam",
}

PLOT_STYLES = {
    "ResNet50": {"color": "#1f77b4", "linestyle": "-", "marker": "o"},
    "ResNet50 + SE": {"color": "#ff7f0e", "linestyle": "--", "marker": "s"},
    "ResNet50 + CBAM": {"color": "#2ca02c", "linestyle": "-.", "marker": "^"},
}


def parse_args():
    parser = argparse.ArgumentParser(description="Plot training curves from retrieval experiment logs.")
    parser.add_argument("--outputs-dir", type=str, default="outputs")
    parser.add_argument("--save-dir", type=str, default="outputs/figures")
    return parser.parse_args()


def read_log(path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            rows.append(
                {
                    "epoch": int(row["epoch"]),
                    "loss": float(row["loss"]),
                    "triplet_loss": float(row["triplet_loss"]),
                    "classification_loss": float(row["classification_loss"]),
                    "mAP": float(row["mAP"]),
                    "Recall@1": float(row["Recall@1"]),
                    "Recall@5": float(row["Recall@5"]),
                    "Recall@10": float(row["Recall@10"]),
                }
            )
    return rows


def load_experiments(outputs_dir):
    outputs_dir = Path(outputs_dir)
    experiments = {}
    for label, folder in EXPERIMENTS.items():
        log_path = outputs_dir / folder / "train_log.csv"
        if log_path.exists():
            experiments[label] = read_log(log_path)
        else:
            print(f"Skip missing log: {log_path}")
    return experiments


def plot_metric(experiments, metric, save_path, ylabel=None, include_zero_eval=False):
    plt.figure(figsize=(9, 5.5))
    for label, rows in experiments.items():
        points = rows
        if not include_zero_eval and metric in {"mAP", "Recall@1", "Recall@5", "Recall@10"}:
            points = [row for row in rows if row[metric] > 0]
        if not points:
            continue
        epochs = [row["epoch"] for row in points]
        values = [row[metric] for row in points]
        style = PLOT_STYLES.get(label, {})
        plt.plot(epochs, values, linewidth=2, markersize=3.5, label=label, **style)

    plt.xlabel("Epoch")
    plt.ylabel(ylabel or metric)
    plt.grid(True, linestyle="--", linewidth=0.6, alpha=0.45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=220)
    plt.close()


def plot_loss_components(experiments, save_path):
    metrics = [
        ("loss", "Total Loss"),
        ("classification_loss", "Classification Loss"),
        ("triplet_loss", "Triplet Loss"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for axis, (metric, title) in zip(axes, metrics):
        for label, rows in experiments.items():
            epochs = [row["epoch"] for row in rows]
            values = [row[metric] for row in rows]
            style = PLOT_STYLES.get(label, {})
            axis.plot(epochs, values, linewidth=2, markevery=5, label=label, **style)
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.grid(True, linestyle="--", linewidth=0.6, alpha=0.45)
    axes[0].set_ylabel("Loss")
    axes[-1].legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=220)
    plt.close(fig)


def write_summary(experiments, save_path):
    fieldnames = ["model", "best_epoch", "best_mAP", "Recall@1", "Recall@5", "Recall@10"]
    with Path(save_path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for label, rows in experiments.items():
            valid_rows = [row for row in rows if row["mAP"] > 0]
            if not valid_rows:
                continue
            best = max(valid_rows, key=lambda row: row["mAP"])
            writer.writerow(
                {
                    "model": label,
                    "best_epoch": best["epoch"],
                    "best_mAP": f"{best['mAP']:.6f}",
                    "Recall@1": f"{best['Recall@1']:.6f}",
                    "Recall@5": f"{best['Recall@5']:.6f}",
                    "Recall@10": f"{best['Recall@10']:.6f}",
                }
            )


def main():
    args = parse_args()
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    experiments = load_experiments(args.outputs_dir)
    if not experiments:
        raise RuntimeError(f"No train_log.csv files found under {args.outputs_dir}")

    plot_metric(experiments, "loss", save_dir / "curve_total_loss.png", ylabel="Total Loss", include_zero_eval=True)
    plot_metric(experiments, "mAP", save_dir / "curve_map.png", ylabel="mAP")
    plot_metric(experiments, "Recall@1", save_dir / "curve_recall_at_1.png", ylabel="Recall@1")
    plot_metric(experiments, "Recall@5", save_dir / "curve_recall_at_5.png", ylabel="Recall@5")
    plot_metric(experiments, "Recall@10", save_dir / "curve_recall_at_10.png", ylabel="Recall@10")
    plot_loss_components(experiments, save_dir / "curve_loss_components.png")
    write_summary(experiments, save_dir / "experiment_summary.csv")
    print(f"Saved figures and summary to: {save_dir.resolve()}")


if __name__ == "__main__":
    main()
