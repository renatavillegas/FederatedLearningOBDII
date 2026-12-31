import pytest
import torch
from torch import nn

from src.models.supervised_trainer import SupervisedTrainer
from src.models.trainer import TrainingConfig


class SqueezedLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, features):
        return self.linear(features).squeeze(1)


def test_supervised_evaluate_uses_configurable_threshold():
    model = SqueezedLinear()
    with torch.no_grad():
        model.linear.weight.fill_(1.0)
        model.linear.bias.zero_()
    trainer = SupervisedTrainer(
        model,
        TrainingConfig(learning_rate=0.001, batch_size=2, optimizer="adam", loss="mse", device="cpu"),
        seed=1,
    )
    features = torch.tensor([[-2.0], [0.0], [2.0]])
    labels = torch.tensor([0.0, 0.0, 1.0])

    default_metrics = trainer.evaluate(features, labels)
    calibrated_metrics = trainer.evaluate(features, labels, threshold=0.9)

    assert default_metrics["threshold"] == pytest.approx(0.5)
    assert default_metrics["false_positive_rate"] == pytest.approx(1 / 2)
    assert calibrated_metrics["threshold"] == pytest.approx(0.9)
    assert calibrated_metrics["false_positive_rate"] == pytest.approx(0.0)
