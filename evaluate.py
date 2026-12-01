"""Held-out imitation error and independent-depth policy latency."""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from prefix_data import build_data
from model import Config, Policy, autocast, load_trainable
from train import depths, positive


def load_policy(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    cfg = Config(**saved["config"])
    torch.manual_seed(saved["settings"]["data"]["seed"])
    model = Policy(cfg, device)
    load_trainable(model, saved["weights"])
    return model.eval(), dict(saved["settings"], step=saved["step"])


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def latency_summary(values):
    return dict(count=len(values), mean_ms=float(np.mean(values)),
                p50_ms=float(np.percentile(values, 50)), p95_ms=float(np.percentile(values, 95)))


def write_report(report, output):
    text = json.dumps(report, indent=2)
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n")
    print(text)


def add_common(p):
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--vlm-depths", type=depths, default=(1, 2, 4))
    p.add_argument("--action-depths", type=depths, default=(1, 2, 4))
    p.add_argument("--output")


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_common(p)
    p.add_argument("--data", required=True)
    p.add_argument("--batch", type=positive, default=4)
    p.add_argument("--loader", type=Path, help="path to a relocated dataloader file")
    p.add_argument("--action-manifest", type=Path, help="relocated copy of the training manifest")
    p.add_argument("--max-batches", type=positive)
    p.add_argument("--latency-repeats", type=int, default=20)
    p.add_argument("--warmups", type=int, default=3)
    args = p.parse_args()
    if min(args.warmups, args.latency_repeats) < 0:
        p.error("warmups and latency repeats must be nonnegative")
    device = torch.device(args.device)
    model, settings = load_policy(args.checkpoint, device)
    data_options = dict(settings["data"])
    if args.loader:
        data_options["loader_path"] = str(args.loader.resolve())
    if args.action_manifest:
        if not data_options["action_manifest"]:
            p.error("This checkpoint was trained with native targets")
        data_options["action_manifest"] = str(args.action_manifest.resolve())
    data, collate, signature = build_data(args.data, "val", data_options)
    if signature != settings["signature"]:
        p.error("Evaluation data does not match the checkpoint split")
    total = len(data)
    if args.max_batches and args.max_batches * args.batch < total:
        indices = np.linspace(0, total - 1, args.max_batches * args.batch, dtype=int)
        data = Subset(data, indices.tolist())
    loader = DataLoader(data, batch_size=args.batch, collate_fn=collate)
    pairs = list(itertools.product(args.vlm_depths, args.action_depths))
    absolute = {pair: np.zeros(model.cfg.action_dim) for pair in pairs}
    count = 0
    examples = []
    for images, text, state, actions, mask in itertools.islice(loader, args.max_batches):
        if len(examples) < args.latency_repeats:
            examples.extend(zip(images[:1], text[:1], state[:1]))
        with autocast(device):
            predictions = model(images, text, state.to(device), args.vlm_depths, args.action_depths)
        count += int(mask.sum())
        for pair, y in predictions.items():
            absolute[pair] += ((y.float().cpu() - actions).abs() * mask[..., None]).sum((0, 1)).numpy()
    results = []
    for v, a in pairs:
        times = []
        for i in range(args.latency_repeats + args.warmups if args.latency_repeats else 0):
            image, text, state = examples[i % len(examples)]
            sync(device)
            start = time.perf_counter()
            with autocast(device):
                model((image,), (text,), state[None].to(device), (v,), (a,))[v, a].float().cpu()
            sync(device)
            if i >= args.warmups:
                times.append(1000 * (time.perf_counter() - start))
        results.append(dict(vlm=v, action=a, mae=float(absolute[v, a].mean() / count),
                            mae_by_action_dim=(absolute[v, a] / count).tolist(),
                            latency=latency_summary(times) if times else None))
    write_report(dict(objective=settings["objective"], checkpoint=args.checkpoint,
                      step=settings["step"], device=str(device), validation_episodes=len(data),
                      total_validation_episodes=total, valid_action_steps=count, results=results), args.output)


if __name__ == "__main__":
    main()
