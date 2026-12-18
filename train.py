import argparse
from datetime import datetime
import random
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
import yaml

from common import RUNS, config, dataset, epoch, save_json
from models import build


def train(cfg, device):
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    split, shuffle = [torch.Generator().manual_seed(seed) for _ in range(2)]
    tr, val = random_split(dataset(True), [55000, 5000], generator=split)
    batch = cfg["batch_size"]
    batches = DataLoader(tr, batch, shuffle=True, generator=shuffle)
    validation = DataLoader(val, batch)
    model = build(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    run = RUNS / (cfg["model"] + datetime.now().strftime("_%Y%m%d_%H%M%S_%f"))
    run.mkdir(parents=True)
    print(run, flush=True)
    (run / "config.yaml").write_text(yaml.safe_dump(cfg))
    best = -1
    history = []
    with SummaryWriter(str(run)) as writer:
        for step in range(1, cfg["epochs"] + 1):
            start = perf_counter()
            metrics = epoch(model, batches, device, optimizer)
            elapsed = perf_counter() - start
            valid = epoch(model, validation, device)
            row = {"epoch": step, "train_seconds": elapsed}
            for name, values in [("train", metrics), ("val", valid)]:
                for key in ("loss", "accuracy"):
                    row[f"{name}/{key}"] = values[key]
                    writer.add_scalar(f"{name}/{key}", values[key], step)
            if valid["accuracy"] > best:
                best = valid["accuracy"]
                torch.save(dict(config=cfg, weights=model.state_dict(), epoch=step),
                           run / "best.pt")
            history.append(row)
            save_json(run / "history.json", history)
            print(row, flush=True)
    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", nargs="+", required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    for path in args.config:
        cfg = config(path)
        if args.epochs is not None:
            cfg["epochs"] = args.epochs
        if cfg["epochs"] < 1:
            parser.error("epochs must be positive")
        train(cfg, args.device)
