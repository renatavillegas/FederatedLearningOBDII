#!/usr/bin/env python
"""Generate clean, English-language UMAP error and decision visualizations with high-contrast darker colors and bottom legends."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import umap

from src.config import load_yaml
from src.data.preprocess import Standardizer
from src.experiments.common import ExperimentData
from src.models.model import build_model


def plot_umap_for_scenario(scenario: str, data_config_path: str, run_subdir: str, prefix: str):
    print(f"\n=======================================================")
    print(f"Generating UMAP for scenario: {scenario}")
    print(f"Run dir: {run_subdir}")
    print(f"=======================================================")
    data = ExperimentData(ROOT / data_config_path)
    model_config = load_yaml(ROOT / "configs/model.yaml")
    run_dir = ROOT / run_subdir

    scaler = Standardizer.load(run_dir / "scaler.json")
    state = torch.load(run_dir / "model.pt", map_location="cpu")

    model = build_model(model_config, len(scaler.feature_columns), seed=42)
    model.load_state_dict(state)
    model.eval()

    test_frame = data.partition("test")
    labels = data.labels(test_frame)
    feats = data.features(test_frame, scaler)

    with torch.no_grad():
        x_t = torch.as_tensor(feats, dtype=torch.float32)
        latent = model.encoder(x_t).numpy()
        preds = model.decoder(torch.as_tensor(latent, dtype=torch.float32)).numpy()

    errors = np.mean(np.sort((feats - preds) ** 2, axis=1)[:, -6:], axis=1)

    val_norm = data.normal_real_partition("validation")
    val_feats = data.features(val_norm, scaler)
    with torch.no_grad():
        val_preds = model(torch.as_tensor(val_feats, dtype=torch.float32)).numpy()
    val_errors = np.mean(np.sort((val_feats - val_preds) ** 2, axis=1)[:, -6:], axis=1)
    thresh_p95 = float(np.percentile(val_errors, 95))

    tp = int(np.sum((labels == 1) & (errors >= thresh_p95)))
    fp = int(np.sum((labels == 0) & (errors >= thresh_p95)))
    fn = int(np.sum((labels == 1) & (errors < thresh_p95)))
    tn = int(np.sum((labels == 0) & (errors < thresh_p95)))
    total = len(labels)

    prec = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    fpr = fp / (fp + tn) * 100 if (fp + tn) > 0 else 0

    print(f"Fitting UMAP on {len(latent)} test latent vectors (scenario={scenario})...")
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
    embedding = reducer.fit_transform(latent)

    out_dir = ROOT / "ArtigoMO809/figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------
    # 1. Continuous Reconstruction Error Plot (Clean, No Info Box)
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=250)
    sc = ax.scatter(
        embedding[:, 0],
        embedding[:, 1],
        c=errors,
        cmap="inferno",
        s=13,
        alpha=0.9,
        edgecolors="none",
        rasterized=True,
    )
    ax.axis("off")

    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Reconstruction Error (Top 5% MSE)", fontsize=10, fontweight="bold")
    cbar.ax.axhline(thresh_p95, color="#0284c7", linestyle="--", linewidth=2.2)
    cbar.ax.text(
        1.15,
        thresh_p95,
        f"P-95 Threshold\n({thresh_p95:.2f})",
        color="#0369a1",
        fontweight="bold",
        va="center",
        fontsize=8.5,
        transform=cbar.ax.get_yaxis_transform(),
    )

    fig.tight_layout()
    error_path = out_dir / f"{prefix}_errors_p95.png"
    fig.savefig(error_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved clean error map: {error_path}")

    # -------------------------------------------------------------
    # 2. Operational Decision (Darker, High-Contrast Colors, Bottom Legend)
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=250)

    mask_fn = (labels == 1) & (errors < thresh_p95)
    mask_fp = (labels == 0) & (errors >= thresh_p95)
    mask_tn = (labels == 0) & (errors < thresh_p95)
    mask_tp = (labels == 1) & (errors >= thresh_p95)

    # Darker, high-contrast palette
    c_tn = "#1e40af"  # Deep royal navy blue
    c_fn = "#334155"  # Dark charcoal slate
    c_tp = "#991b1b"  # Dark crimson red
    c_fp = "#c2410c"  # Dark burnt rust orange

    ax.scatter(
        embedding[mask_tn, 0],
        embedding[mask_tn, 1],
        c=c_tn,
        label=f"TN: {tn} ({tn/total*100:.1f}%)",
        s=12,
        alpha=0.75,
        edgecolors="none",
        rasterized=True,
    )
    ax.scatter(
        embedding[mask_fn, 0],
        embedding[mask_fn, 1],
        c=c_fn,
        label=f"FN: {fn} ({fn/total*100:.1f}%)",
        s=12,
        alpha=0.75,
        edgecolors="none",
        rasterized=True,
    )
    ax.scatter(
        embedding[mask_tp, 0],
        embedding[mask_tp, 1],
        c=c_tp,
        label=f"TP: {tp} ({tp/total*100:.1f}%)",
        s=15,
        alpha=0.9,
        edgecolors="none",
        rasterized=True,
    )
    ax.scatter(
        embedding[mask_fp, 0],
        embedding[mask_fp, 1],
        c=c_fp,
        label=f"FP: {fp} ({fp/total*100:.1f}%)",
        s=17,
        alpha=0.95,
        edgecolors="none",
        rasterized=True,
    )

    ax.axis("off")
    # Place legend cleanly at the BOTTOM so it does not cover any points
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.04),
        ncol=4,
        fontsize=8.5,
        frameon=True,
        facecolor="white",
        edgecolor="#94a3b8",
        framealpha=0.95,
        handletextpad=0.2,
        columnspacing=0.8,
    )

    fig.tight_layout()
    decision_path = out_dir / f"{prefix}_p95_decision.png"
    fig.savefig(decision_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved clean decision map with bottom legend: {decision_path}")


def main():
    # 1. IID FedAvg (seed 42)
    plot_umap_for_scenario(
        scenario="IID FedAvg",
        data_config_path="configs/data_sensors_client_holdout_iid.yaml",
        run_subdir="results/runs/sensors_only_client_holdout/iid/fedavg_normal_only/seed_42",
        prefix="fedavg_umap",
    )

    # 2. Quantity-skew FedAvg (seed 42)
    plot_umap_for_scenario(
        scenario="Quantity-skew (Non-IID) FedAvg",
        data_config_path="configs/data_sensors_client_holdout_quantity.yaml",
        run_subdir="results/runs/sensors_only_client_holdout/quantity_skew/fedavg_normal_only/seed_42",
        prefix="fedavg_umap_non_iid",
    )

    # 3. Quantity-skew FedProx (seed 42)
    plot_umap_for_scenario(
        scenario="Quantity-skew (Non-IID) FedProx (mu=0.1)",
        data_config_path="configs/data_sensors_client_holdout_quantity.yaml",
        run_subdir="results/runs/sensors_only_client_holdout/quantity_skew/fedprox_mu_0.1_normal_only/seed_42",
        prefix="fedprox_umap_non_iid",
    )


if __name__ == "__main__":
    main()
