#!/usr/bin/env python
"""Generate and synchronize all paper figures for the shared client holdout split.

Figures generated:
1. ArtigoMO809/figures/roc_precision_recall_client_holdout_seeds_7_21_42.png (Figure 5)
2. ArtigoMO809/figures/client_test_operating_point_quantity_skew.png (Figure 6a)
3. ArtigoMO809/figures/client_test_auc_quantity_skew.png (Figure 6b)
4. ArtigoMO809/figures/fedavg_umap_errors_p95.png (Figure 4a)
5. ArtigoMO809/figures/fedavg_umap_p95_decision.png (Figure 4b)
6. ArtigoMO809/figures/fedprox_umap_non_iid_errors_p95.png (Figure 4c)
7. ArtigoMO809/figures/fedprox_umap_non_iid_p95_decision.png (Figure 4d)
"""

import math
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np
import pandas as pd
import torch
import umap
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.config import load_yaml
from src.data.preprocess import Standardizer
from src.evaluation.report import RunEvaluator, RunSpec
from src.experiments.common import ExperimentData
from src.models.model import build_model
import scripts.plot_client_holdout_results as pch_results

OUT_FIGURES = ROOT / "ArtigoMO809/figures"
OUT_FIGURES.mkdir(parents=True, exist_ok=True)
SEEDS = (7, 21, 42)
RECALL_GRID = np.linspace(0.0, 1.0, 501)
FPR_GRID = np.linspace(0.0, 1.0, 501)
UMAP_ERROR_COLOR_MAX = 43.0


# =========================================================================
# 1. Figure 5: ROC and Precision-Recall Curves (Shared Split)
# =========================================================================

def _interpolate_precision(labels: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, float]:
    precision, recall, _ = precision_recall_curve(labels, scores)
    ap = float(average_precision_score(labels, scores))
    order = np.argsort(recall, kind="stable")
    recall_asc = recall[order]
    prec_asc = precision[order]
    uniq_recall, inv = np.unique(recall_asc, return_inverse=True)
    max_prec = np.zeros_like(uniq_recall)
    np.maximum.at(max_prec, inv, prec_asc)
    interpolated = np.interp(RECALL_GRID, uniq_recall, max_prec)
    return interpolated, ap


def _interpolate_tpr(labels: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, float]:
    fpr, tpr, _ = roc_curve(labels, scores)
    roc_auc = float(roc_auc_score(labels, scores))
    interpolated = np.interp(FPR_GRID, fpr, tpr)
    interpolated[0] = 0.0
    interpolated[-1] = 1.0
    return interpolated, roc_auc


def _evaluate_series(
    scenario: str,
    method: str,
    base_path: Path,
    data: ExperimentData,
    evaluator: RunEvaluator,
    test_clients: np.ndarray,
):
    seed_pr_curves, seed_roc_curves = [], []
    seed_aps, seed_aucs = [], []

    test_frame = data.partition("test")
    test_labels = data.labels(test_frame)
    kind = "centralized" if "centralized" in method else ("local" if "local" in method else "federated")
    run_scenario = "all" if kind == "centralized" else scenario

    seed_pr_curves, seed_roc_curves = [], []
    seed_aps, seed_aucs = [], []

    for seed in SEEDS:
        run_dir = base_path / f"seed_{seed}"
        if not run_dir.exists():
            raise FileNotFoundError(f"Missing run directory: {run_dir}")
        run_spec = RunSpec(run_scenario, method, seed, run_dir)
        views = list(evaluator._views(run_spec))

        client_pr_curves, client_roc_curves = [], []
        client_aps, client_aucs = [], []

        for view, model, scaler in views:
            feats = data.features(test_frame, scaler)
            with torch.no_grad():
                preds = model(torch.as_tensor(feats, dtype=torch.float32)).numpy()
            errors = np.mean(np.sort((feats - preds) ** 2, axis=1)[:, -6:], axis=1)

            for client in sorted(pd.unique(test_clients), key=lambda c: int(str(c).split("_")[-1])):
                if run_spec.kind == "local" and view != client:
                    continue
                mask = test_clients == client
                pr_c, ap_c = _interpolate_precision(test_labels[mask], errors[mask])
                roc_c, auc_c = _interpolate_tpr(test_labels[mask], errors[mask])

                client_pr_curves.append(pr_c)
                client_roc_curves.append(roc_c)
                client_aps.append(ap_c)
                client_aucs.append(auc_c)

        seed_pr_curves.append(np.mean(client_pr_curves, axis=0))
        seed_roc_curves.append(np.mean(client_roc_curves, axis=0))
        seed_aps.append(np.mean(client_aps))
        seed_aucs.append(np.mean(client_aucs))

    mean_pr = np.mean(seed_pr_curves, axis=0)
    std_pr = np.std(seed_pr_curves, axis=0, ddof=1)
    mean_roc = np.mean(seed_roc_curves, axis=0)
    std_roc = np.std(seed_roc_curves, axis=0, ddof=1)
    return mean_pr, std_pr, mean_roc, std_roc, float(np.mean(seed_aps)), float(np.std(seed_aps, ddof=1)), float(np.mean(seed_aucs)), float(np.std(seed_aucs, ddof=1))


def generate_roc_pr_figure():
    print("\n--- Generating Figure 5: ROC and Precision-Recall Curves (Shared Split) ---")
    data_shared = ExperimentData(ROOT / "configs/data_sensors_client_holdout_shared.yaml")
    model_config = load_yaml(ROOT / "configs/model.yaml")
    evaluator = RunEvaluator(data_shared, model_config, score_aggregation="top_5_percent")

    test_clients = (
        data_shared.partition("test")
        .index.map(data_shared.clients.load("quantity_skew_test").set_index("row_id")["client"])
        .to_numpy()
    )

    base_runs = ROOT / "results/runs/sensors_only_client_holdout_shared"
    series = [
        (
            "Centralized (Invariant)",
            "quantity_skew",
            "centralized_normal_only_sensors105_client_quantity_skew_latent8",
            base_runs / "all/centralized_normal_only_sensors105_client_quantity_skew_latent8",
            "#222222",
            "-",
        ),
        (
            "FedAvg - IID",
            "iid",
            "fedavg_normal_only",
            base_runs / "iid/fedavg_normal_only",
            "#2a78d6",
            "-",
        ),
        (
            "Local - IID",
            "iid",
            "local_normal_only",
            base_runs / "iid/local_normal_only",
            "#4C72B0",
            ":",
        ),
        (
            "FedAvg - Quantity-skew",
            "quantity_skew",
            "fedavg_normal_only",
            base_runs / "quantity_skew/fedavg_normal_only",
            "#1baf7a",
            "-",
        ),
        (
            "FedProx ($\\mu=0.01$) - Quantity-skew",
            "quantity_skew",
            "fedprox_mu_0.01_normal_only",
            base_runs / "quantity_skew/fedprox_mu_0.01_normal_only",
            "#8f63b8",
            "-.",
        ),
        (
            "Local - Quantity-skew",
            "quantity_skew",
            "local_normal_only",
            base_runs / "quantity_skew/local_normal_only",
            "#eb6834",
            "--",
        ),
    ]

    fig, (roc_ax, pr_ax) = plt.subplots(1, 2, figsize=(14, 6))

    for label, scen, meth, path, color, ls in series:
        print(f"Evaluating {label}...")
        mean_pr, std_pr, mean_roc, std_roc, m_ap, s_ap, m_auc, s_auc = _evaluate_series(
            scen, meth, path, data_shared, evaluator, test_clients
        )
        roc_label = f"{label}: ROC-AUC {m_auc:.3f} ± {s_auc:.3f}"
        roc_ax.plot(FPR_GRID, mean_roc, label=roc_label, color=color, linestyle=ls, linewidth=1.8)
        roc_ax.fill_between(
            FPR_GRID,
            np.clip(mean_roc - std_roc, 0.0, 1.0),
            np.clip(mean_roc + std_roc, 0.0, 1.0),
            color=color,
            alpha=0.12,
        )

        pr_label = f"{label}: AP {m_ap:.3f} ± {s_ap:.3f}"
        pr_ax.plot(RECALL_GRID, mean_pr, label=pr_label, color=color, linestyle=ls, linewidth=1.8)
        pr_ax.fill_between(
            RECALL_GRID,
            np.clip(mean_pr - std_pr, 0.0, 1.0),
            np.clip(mean_pr + std_pr, 0.0, 1.0),
            color=color,
            alpha=0.12,
        )

    roc_ax.plot([0, 1], [0, 1], linestyle=":", color="#777777", label="No-skill reference")
    roc_ax.set(
        xlim=(0.0, 1.0),
        ylim=(0.0, 1.02),
        xlabel="False Positive Rate (FPR)",
        ylabel="True Positive Rate (Recall)",
    )
    roc_ax.grid(alpha=0.25)
    roc_ax.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.9)

    pr_ax.axhline(0.5, linestyle=":", color="#777777", label="No-skill prevalence (0.500)")
    pr_ax.set(
        xlim=(0.0, 1.0),
        ylim=(0.0, 1.02),
        xlabel="Recall",
        ylabel="Precision",
    )
    pr_ax.grid(alpha=0.25)
    pr_ax.legend(loc="lower left", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.9)

    fig.tight_layout()
    out_path = OUT_FIGURES / "roc_precision_recall_client_holdout_seeds_7_21_42.png"
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure 5 saved at: {out_path}")


# =========================================================================
# 2. Figure 6: Per-client Performance (Shared Split)
# =========================================================================

def generate_per_client_figures():
    print("\n--- Generating Figure 6: Per-client performance (Shared Split) ---")
    metrics_p95 = ROOT / "results/metrics/sensors_only_client_holdout_shared/client_test/p95/quantity_skew/summary.csv"
    fig_dir = ROOT / "results/figures/sensors_only_client_holdout_shared/quantity_skew"
    fig_dir.mkdir(parents=True, exist_ok=True)

    pr_path, op_path = pch_results.plot_client_performance(
        metrics_p95, fig_dir, "quantity_skew", include_method="fedprox_mu_0.01_normal_only"
    )
    
    # Copy to ArtigoMO809/figures/
    shutil.copy(op_path, OUT_FIGURES / "client_test_operating_point_quantity_skew.png")
    shutil.copy(pr_path, OUT_FIGURES / "client_test_auc_quantity_skew.png")
    print(f"Figure 6a copied to: {OUT_FIGURES / 'client_test_operating_point_quantity_skew.png'}")
    print(f"Figure 6b copied to: {OUT_FIGURES / 'client_test_auc_quantity_skew.png'}")


# =========================================================================
# 3. Figure 4: UMAP Projections (Shared Split)
# =========================================================================

def _plot_umap_panel(data_config_path: str, run_subdir: str, prefix: str):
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

    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
    embedding = reducer.fit_transform(latent)

    # 1. Continuous Reconstruction Error Map
    fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=250)
    sc = ax.scatter(
        embedding[:, 0],
        embedding[:, 1],
        c=errors,
        cmap="inferno",
        norm=PowerNorm(
            gamma=0.5,
            vmin=0.0,
            vmax=UMAP_ERROR_COLOR_MAX,
        ),
        s=13,
        alpha=0.9,
        edgecolors="none",
        rasterized=True,
    )
    ax.axis("off")
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_title("Top-5% MSE", fontsize=10, fontweight="bold", pad=8)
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
    err_path = OUT_FIGURES / f"{prefix}_errors_p95.png"
    fig.savefig(err_path, dpi=250, bbox_inches="tight")
    plt.close(fig)

    # 2. Operational Decision Map
    fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=250)
    mask_fn = (labels == 1) & (errors < thresh_p95)
    mask_fp = (labels == 0) & (errors >= thresh_p95)
    mask_tn = (labels == 0) & (errors < thresh_p95)
    mask_tp = (labels == 1) & (errors >= thresh_p95)

    ax.scatter(
        embedding[mask_tn, 0],
        embedding[mask_tn, 1],
        c="#0072B2",
        label="TN (Nominal)",
        marker="o",
        s=18,
        alpha=0.4,
        edgecolors="none",
        rasterized=True,
    )
    ax.scatter(
        embedding[mask_fn, 0],
        embedding[mask_fn, 1],
        c="#D55E00",
        label="FN (Undetected)",
        marker="v",
        s=34,
        alpha=1.0,
        edgecolors="white",
        linewidths=0.35,
        rasterized=True,
    )
    ax.scatter(
        embedding[mask_fp, 0],
        embedding[mask_fp, 1],
        c="#CC79A7",
        label="FP (False Alarm)",
        marker="s",
        s=34,
        alpha=1.0,
        edgecolors="white",
        linewidths=0.35,
        rasterized=True,
    )
    ax.scatter(
        embedding[mask_tp, 0],
        embedding[mask_tp, 1],
        c="#009E73",
        label="TP (Detected)",
        marker="^",
        s=34,
        alpha=1.0,
        edgecolors="white",
        linewidths=0.35,
        rasterized=True,
    )

    ax.axis("off")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        fontsize=9,
        handletextpad=0.2,
        columnspacing=0.8,
    )
    fig.tight_layout()
    dec_path = OUT_FIGURES / f"{prefix}_p95_decision.png"
    fig.savefig(dec_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved UMAP panel: {err_path} and {dec_path}")


def generate_umap_figures():
    print("\n--- Generating Figure 4: UMAP Projections (Shared Split) ---")
    # IID FedAvg
    _plot_umap_panel(
        data_config_path="configs/data_sensors_client_holdout_shared.yaml",
        run_subdir="results/runs/sensors_only_client_holdout_shared/iid/fedavg_normal_only/seed_42",
        prefix="fedavg_umap",
    )
    # Quantity-skew FedProx (mu=0.01)
    _plot_umap_panel(
        data_config_path="configs/data_sensors_client_holdout_shared.yaml",
        run_subdir="results/runs/sensors_only_client_holdout_shared/quantity_skew/fedprox_mu_0.01_normal_only/seed_42",
        prefix="fedprox_umap_non_iid",
    )


def main():
    generate_roc_pr_figure()
    generate_per_client_figures()
    generate_umap_figures()
    print("\n[SUCCESS] All paper figures successfully updated with shared client holdout results!")


if __name__ == "__main__":
    main()
