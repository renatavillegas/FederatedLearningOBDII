from src.federated.server import FederatedRunSettings


def _run_config(runs_dir: str) -> dict[str, str | int | float | bool]:
    return {
        "scenario": "quantity_skew",
        "method": "fedavg",
        "proximal-mu": 0.0,
        "seed": 42,
        "normal-only-real": True,
        "data-config": "configs/data.yaml",
        "model-config": "configs/model.yaml",
        "experiments-config": "configs/experiments.yaml",
        "edge-client-id": "client_2",
        "max-rounds": 200,
        "runs-dir": runs_dir,
    }


def test_run_settings_accepts_runs_directory_override():
    settings = FederatedRunSettings.from_run_config(
        _run_config("results/runs/raspberry_shared")
    )

    assert settings.runs_dir == "results/runs/raspberry_shared"


def test_run_settings_leaves_runs_directory_to_experiment_config_when_empty():
    settings = FederatedRunSettings.from_run_config(_run_config(""))

    assert settings.runs_dir is None
