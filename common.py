import json
from pathlib import Path

import torch
from torch import nn
import yaml

from models import build

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "experiments"


def config(path):
    base = yaml.safe_load((ROOT / "configs/base.yaml").read_text())
    return base | yaml.safe_load(Path(path).read_text())


def dataset(train):
    from torchvision import datasets, transforms
    return datasets.MNIST(ROOT / "data", train=train, download=True,
                          transform=transforms.ToTensor())


def load(path, device="cpu"):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    model = build(checkpoint["config"])
    model.load_state_dict(checkpoint["weights"])
    return model.to(device).eval()


def save_json(path, values):
    path.write_text(json.dumps(values, indent=2) + "\n")


def epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = torch.zeros((), device=device)
    predictions, labels = [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            scores = model(x)
            if scores.shape != (len(y), 10):
                raise ValueError(f"Expected [batch, 10], got {scores.shape}")
            loss = nn.functional.cross_entropy(scores, y)
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += loss.detach() * len(y)
            predictions.append(scores.detach().argmax(1))
            labels.append(y)
    y = torch.cat(labels).cpu()
    pred = torch.cat(predictions).cpu()
    matrix = torch.bincount(10 * y + pred, minlength=100).reshape(10, 10)
    return dict(loss=loss_sum.item() / len(y), accuracy=(y == pred).sum().item() / len(y),
                confusion=matrix.tolist())
