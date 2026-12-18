import argparse
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from common import dataset, epoch, load, save_json


@torch.inference_mode()
def benchmark(model, device):
    x = torch.zeros(1, 1, 28, 28, device=device)
    # Count only multiply-accumulates in explicit Linear and Conv2d calls.
    macs = 0

    def count(layer, inputs, output):
        nonlocal macs
        macs += output.numel() * layer.weight[0].numel()

    hooks = [m.register_forward_hook(count) for m in model.modules()
             if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d))]
    model(x)
    for handle in hooks:
        handle.remove()
    for _ in range(20):
        model(x)
    cuda = x.is_cuda
    if cuda:
        torch.cuda.synchronize(device)
    start = perf_counter()
    for _ in range(200):
        model(x)
    if cuda:
        torch.cuda.synchronize(device)
    return {"ms_per_image": (perf_counter() - start) * 1000 / 200,
            "linear_conv_macs": macs,
            "parameters": sum(p.numel() for p in model.parameters())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    test = DataLoader(dataset(False), batch_size=256)
    for path in args.checkpoint:
        model = load(path, args.device)
        result = benchmark(model, args.device) | epoch(model, test, args.device)
        result["device"] = args.device
        save_json(path.with_suffix(".test.json"), result)
        print(path.parent.name, {k: v for k, v in result.items() if k != "confusion"})
