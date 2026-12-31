#!/usr/bin/env python
"""Supervised centralized baseline: trains a binary MLP on all labelled training data.

The classifier uses the same architecture as the autoencoder encoder with a binary
classification head: Input(105) → Dense(32, ReLU) → Dense(8, ReLU) → Dense(1).

The scaler is fitted on the global normal-real training partition (same as the autoencoder
baseline) so that feature scales are identical across both models for a fair comparison.
All partitions (train, validation, test) include both normal and anomaly records.

Usage:
    python scripts/run_supervised_centralized.py [--scenario iid] [--seed 42]
    python scripts/run_supervised_centralized.py --scenario iid --pretrained-ae results/runs/.../model.pt
    python scripts/run_supervised_centralized.py --scenario iid --seed 7 --data-config configs/data_sensors_client_holdout_shared.yaml --output-dir results/runs/supervised_centralized_shared/iid/seed_7 --evaluate-only
"""

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_yaml, set_project_root
from src.evaluation.metrics import detection_metrics, select_threshold_quantile
from src.experiments.common import (
    EarlyStopping,
    ExperimentData,
    fit_normal_real_preprocessing,
)
from src.models.classifier import build_classifier
from src.models.supervised_trainer import SupervisedTrainer
from src.models.trainer import TrainingConfig, set_seed

ROOT = Path(__file__).resolve().parents[1]


def _features_and_labels(
    data: ExperimentData,
    partition_name: str,
    scaler,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load a full partition (all classes) and return scaled features + binary labels."""
    frame = data.partition(partition_name)
    features = data.features(frame, scaler)
    labels = torch.tensor(data.labels(frame), dtype=torch.float32)
    return features, labels


def run(
    scenario: str,
    seed: int,
    max_epochs: int,
    patience: int,
    learning_rate: float,
    batch_size: int,
    data_config: str,
    model_config_path: str,
    output_dir: Path,
    pretrained_ae: Path | None,
    evaluate_only: bool = False,
) -> dict:
    set_seed(seed)
    set_project_root(str(ROOT))

    model_config = load_yaml(model_config_path)
    data = ExperimentData(data_config)

    # Scaler is fitted on normal-real training records only — same as the autoencoder baseline —
    # so that both models operate in the same feature space and are directly comparable.
    _, scaler, feature_metadata = fit_normal_real_preprocessing(data)

    train_x, train_y = _features_and_labels(data, "train", scaler)
    val_x, val_y = _features_and_labels(data, "validation", scaler)
    test_x, test_y = _features_and_labels(data, "test", scaler)

    n_features = train_x.shape[1]
    n_anomaly_train = int(train_y.sum().item())
    n_normal_train = int(len(train_y) - n_anomaly_train)
    print(f"Train: {len(train_x)} records ({n_normal_train} normal, {n_anomaly_train} anomaly)")
    print(f"Val:   {len(val_x)} records | Test: {len(test_x)} records")

    model = build_classifier(model_config, n_features, seed)
    print(f"Classifier: {model.config}")

    train_cfg = TrainingConfig(
        learning_rate=learning_rate,
        batch_size=batch_size,
        optimizer="adam",
        loss="mse",
        device="cpu",
    )
    trainer = SupervisedTrainer(model, train_cfg, seed)
    history: list[dict] = []
    previous_summary: dict | None = None
    if evaluate_only:
        checkpoint = output_dir / "model.pt"
        summary_path = output_dir / "summary.json"
        if not checkpoint.is_file() or not summary_path.is_file():
            raise FileNotFoundError(
                f"--evaluate-only requires model.pt and summary.json in {output_dir}"
            )
        previous_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        expected = {
            "scenario": scenario,
            "seed": seed,
            "architecture": "105-32-8-1",
            "n_train": len(train_x),
            "n_anomaly_train": n_anomaly_train,
            "n_features": n_features,
        }
        mismatches = {
            key: (previous_summary.get(key), value)
            for key, value in expected.items()
            if previous_summary.get(key) != value
        }
        if mismatches:
            raise ValueError(f"Checkpoint summary does not match current data/run: {mismatches}")
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    else:
        if pretrained_ae is not None:
            ae_state = torch.load(pretrained_ae, weights_only=True, map_location="cpu")
            copied = model.load_encoder_weights_from_autoencoder(ae_state)
            print(f"[transfer] Copied {copied} encoder weight tensors from autoencoder.")

        early_stopping = EarlyStopping(patience=patience, min_delta=0.0)
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        start = time.perf_counter()
        for epoch in range(1, max_epochs + 1):
            result = trainer.train(train_x, train_y, epochs=1)
            val_metrics = trainer.evaluate(val_x, val_y)
            improved = early_stopping.update(val_metrics["bce_loss"], epoch)
            if improved:
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            history.append(
                {
                    "epoch": epoch,
                    "train_bce": result.epoch_reconstruction_loss[-1],
                    "val_bce": val_metrics["bce_loss"],
                    "val_f1": val_metrics["f1"],
                    "val_precision": val_metrics["precision"],
                    "val_recall": val_metrics["recall"],
                }
            )
            if early_stopping.should_stop:
                break

        model.load_state_dict(best_state)

    test_metrics = trainer.evaluate(test_x, test_y)
    test_frame = data.partition("test")
    normal_real_validation = data.normal_real_partition("validation")
    normal_real_validation_x = data.features(normal_real_validation, scaler)
    calibration_scores = trainer.predict_proba(normal_real_validation_x)
    test_scores = trainer.predict_proba(test_x)
    test_labels = data.labels(test_frame)
    test_score_by_row = pd.Series(test_scores, index=test_frame.index)
    client_test_frames = {
        client: data.client_rows(f"{scenario}_test", client)
        for client in data.client_names(scenario)
    }
    test_by_threshold = {}
    for quantile in (0.95, 0.99):
        selection = select_threshold_quantile(calibration_scores, quantile)
        client_metrics = {}
        for client, client_frame in client_test_frames.items():
            client_scores = test_score_by_row.loc[client_frame.index].to_numpy()
            client_labels = data.labels(client_frame)
            client_metrics[client] = detection_metrics(
                client_scores, client_labels, selection.threshold
            )
        test_by_threshold[f"p{int(quantile * 100)}"] = {
            "threshold": selection.threshold,
            "validation_normal_real_count": int(len(calibration_scores)),
            "validation_normal_real_flagged": int(
                (calibration_scores >= selection.threshold).sum()
            ),
            "validation_normal_real_false_positive_rate": float(
                (calibration_scores >= selection.threshold).mean()
            ),
            "test_pooled": detection_metrics(test_scores, test_labels, selection.threshold),
            "test_clients": client_metrics,
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    summary = dict(previous_summary or {})
    summary.update({
        "scenario": scenario,
        "method": "supervised_mlp_centralized",
        "architecture": "105-32-8-1",
        "seed": seed,
        "scaler": "normal_real_train_global",
        "n_train": len(train_x),
        "n_anomaly_train": n_anomaly_train,
        "n_features": n_features,
        "pretrained_ae": (
            str(pretrained_ae)
            if pretrained_ae
            else (previous_summary or {}).get("pretrained_ae")
        ),
        "test": test_metrics,
        "test_by_threshold": test_by_threshold,
        "threshold_calibration": "normal_real_validation_probability_quantile",
    })
    if not evaluate_only:
        summary.update({
            "best_epoch": early_stopping.best_step,
            "best_val_bce": early_stopping.best_value,
            "epochs_run": len(history),
            "stopped_early": early_stopping.should_stop,
            "total_seconds": time.perf_counter() - start,
        })
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if not evaluate_only:
        (output_dir / "history.json").write_text(
            json.dumps({"epochs": history}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (output_dir / "features.json").write_text(
            json.dumps(feature_metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        torch.save(best_state, output_dir / "model.pt")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("iid", "quantity_skew"), default="iid")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--data-config",
        help="Defaults to configs/data_sensors_client_holdout_<scenario>.yaml",
    )
    parser.add_argument("--model-config", default="configs/model.yaml")
    parser.add_argument(
        "--pretrained-ae",
        help="Path to a pretrained autoencoder model.pt for encoder weight transfer.",
    )
    parser.add_argument(
        "--output-dir",
        help="Defaults to results/runs/supervised_centralized/<scenario>/seed_<seed>",
    )
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Re-evaluate an existing model.pt in --output-dir using validation-calibrated thresholds.",
    )
    args = parser.parse_args()

    variant = "transfer_ae" if args.pretrained_ae else "scratch"
    data_config = args.data_config or f"configs/data_sensors_client_holdout_{args.scenario}.yaml"
    output_dir = Path(
        args.output_dir
        or f"results/runs/supervised_centralized/{args.scenario}/{variant}/seed_{args.seed}"
    )
    pretrained_ae = Path(args.pretrained_ae) if args.pretrained_ae else None

    run(
        scenario=args.scenario,
        seed=args.seed,
        max_epochs=args.epochs,
        patience=args.patience,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        data_config=data_config,
        model_config_path=args.model_config,
        output_dir=output_dir,
        pretrained_ae=pretrained_ae,
        evaluate_only=args.evaluate_only,
    )


if __name__ == "__main__":
    main()
