"""DOMINO behavior cloning with Hugging Face Accelerate."""
import argparse
import itertools
import json
import math
import os
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.utils import GradientAccumulationPlugin, broadcast
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm

from prefix_data import add_options, build_data, options
from model import MODEL_ID, MODEL_REVISION, Config, Policy, load_trainable, masked_loss, trainable_state

import sys
import pdb as pdb_original

class ForkedPdb(pdb_original.Pdb):
    """A Pdb subclass that may be used
    from a forked multiprocessing child
    """
    def interaction(self, *args, **kwargs):
        _stdin = sys.stdin
        try:
            sys.stdin = open('/dev/stdin')
            pdb_original.Pdb.interaction(self, *args, **kwargs)
        finally:
            sys.stdin = _stdin


def depths(value):
    try:
        parsed = tuple(sorted(set(map(int, value.split(",")))))
        if parsed[0] > 0:
            return parsed
    except (ValueError, IndexError):
        pass
    raise argparse.ArgumentTypeError("expected comma-separated positive depths")


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def atomic_save(data, path):
    temp = path.with_suffix(".tmp")
    torch.save(data, temp)
    os.replace(temp, path)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--objective", choices=["final", "anytime"], required=True)
    p.add_argument("--vlm-depths", type=depths, default=(1, 2, 4))
    p.add_argument("--action-depths", type=depths, default=(1, 2, 4))
    p.add_argument("--steps", type=positive, default=6000)
    p.add_argument("--hours", type=float, default=4.5)
    p.add_argument("--batch", type=positive, default=4, help="microbatch per GPU")
    p.add_argument("--grad-accum", type=positive, default=1,
                   help="microbatches per optimizer update")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--save-every", type=positive, default=250)
    p.add_argument("--log-every", type=positive, default=25)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--max-demos", type=int, default=0)
    add_options(p, positive)
    p.add_argument("--vlm-layers", type=positive, default=2)
    p.add_argument("--rank", type=positive, default=16)
    p.add_argument("--model-id", default=MODEL_ID)
    p.add_argument("--revision", help="defaults to the pinned revision for the standard model")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--tiny", action="store_true", help="CPU smoke tests")
    return p


def stage(rank, message):
    print(f"[rank {rank}] {message}", flush=True)


def main():
    start = time.monotonic()
    p = parser()
    args = p.parse_args()
    if (not math.isfinite(args.hours) or args.hours <= 0 or args.workers < 0
            or args.max_demos < 0 or not math.isfinite(args.lr) or args.lr <= 0):
        p.error("hours and lr must be positive; workers and max-demos must be nonnegative")
    stage(os.environ.get("RANK", "0"), "Initializing Accelerate")
    accelerator = Accelerator(gradient_accumulation_plugin=GradientAccumulationPlugin(
        num_steps=args.grad_accum, sync_with_dataloader=False))
    stage(accelerator.process_index, f"Accelerate ready on {accelerator.device}")
    try:
        run(args, accelerator, start)
    finally:
        accelerator.end_training()


def run(args, accelerator, start):
    device = accelerator.device
    world, rank_id = accelerator.num_processes, accelerator.process_index
    path = args.out / "last.pt"
    if args.resume != path.exists():
        raise ValueError(f"Use --resume for an existing {path}; otherwise select a fresh --out")
    saved = torch.load(path, map_location="cpu", weights_only=True) if args.resume else None
    data_options = options(args)
    stage(rank_id, f"Indexing DOMINO episodes in {args.data}")
    data, collate, signature = build_data(args.data, "train", data_options)
    stage(rank_id, f"Indexed {len(data)} training episodes")
    settings = dict(objective=args.objective, vlm=args.vlm_depths, action=args.action_depths,
                    batch=args.batch, grad_accum=args.grad_accum, world=world, lr=args.lr, data=data_options,
                    signature=signature)
    cfg = Config(model_id=args.model_id, revision=args.revision or (MODEL_REVISION if args.model_id == MODEL_ID else "main"),
                 vlm_layers=args.vlm_layers,
                 rank=args.rank, chunk=args.chunk, tiny=args.tiny, width=32 if args.tiny else 256,
                 state_dim=0, action_dim=collate.action_dim)
    if saved:
        if settings != dict({"grad_accum": 1}, **saved["settings"]):
            raise ValueError("Resume requires matching objectives, data, seed, LR and batch layout")
        if cfg.revision == "main":
            cfg.revision = saved["config"]["revision"]
        if asdict(cfg) != saved["config"]:
            raise ValueError("Model configuration differs from the checkpoint")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    stage(rank_id, f"Loading {cfg.model_id}" if not cfg.tiny else "Loading CPU smoke model")
    model = Policy(cfg, device)
    if saved:
        load_trainable(model, saved["weights"])
    optimizer = torch.optim.AdamW((x for x in model.parameters() if x.requires_grad), lr=args.lr)
    stage(rank_id, "Model loaded. Preparing model and optimizer with Accelerate")
    policy, optimizer = accelerator.prepare(model, optimizer)
    stage(rank_id, "Model ready")
    step = saved["step"] if saved else 0
    previous_seconds = saved["training_seconds"] if saved else 0.0
    if saved:
        optimizer.load_state_dict(saved["optimizer"])
    # Keep explicit sampler sharding to preserve the existing checkpoint position.
    sampler = DistributedSampler(data, num_replicas=world, rank=rank_id,
                                 seed=args.seed, shuffle=True, drop_last=True)
    samples_per_rank = args.batch * args.grad_accum
    per_epoch = len(sampler) // samples_per_rank
    if not per_epoch:
        raise ValueError("Training split is smaller than one effective global batch")
    v, a = args.vlm_depths, args.action_depths
    if args.objective == "final":
        v, a = v[-1:], a[-1:]
    if rank_id == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        print(json.dumps(dict(train_samples=len(data), world=world, steps_per_epoch=per_epoch, effective_batch=samples_per_rank * world,
                              trainable=sum(x.numel() for x in model.parameters() if x.requires_grad),
                              config=asdict(cfg))), flush=True)

    def save():
        if rank_id == 0:
            atomic_save(dict(config=asdict(cfg), settings=settings, weights=trainable_state(model),
                             optimizer=optimizer.state_dict(), step=step,
                             training_seconds=previous_seconds + time.monotonic() - start), path)
        accelerator.wait_for_everyone()

    def expired():
        elapsed = previous_seconds + time.monotonic() - start
        stop = torch.tensor([rank_id == 0 and elapsed >= args.hours * 3600], device=device)
        return broadcast(stop, from_process=0).item()

    epoch, batch_offset = divmod(step, per_epoch)
    initial_step = step
    update_start = time.monotonic()
    first_batch = True
    with tqdm(total=max(args.steps, step), initial=step, desc=args.objective, unit="update",
              disable=rank_id != 0, dynamic_ncols=True) as progress:
        while step < args.steps and not expired():
            sampler.set_epoch(epoch)
            indices = list(itertools.islice(iter(sampler), batch_offset * samples_per_rank,
                                            per_epoch * samples_per_rank))
            loader = DataLoader(data, batch_size=args.batch, sampler=indices, collate_fn=collate,
                                num_workers=args.workers, pin_memory=device.type == "cuda",
                                multiprocessing_context="spawn" if args.workers else None)
            if first_batch:
                stage(rank_id, f"Reading first batch with {args.workers} loader workers")

            print("microstep starting")
            for microstep, (images, text, state, actions, mask) in enumerate(loader):
                ForkedPdb().set_trace()
                if first_batch:
                    stage(rank_id, "First batch ready. Running forward and backward passes")
                    first_batch = False
                position = microstep % args.grad_accum
                if position == 0:
                    if expired():
                        break
                    optimizer.zero_grad(set_to_none=True)
                    update_loss = torch.zeros((), device=device)
                state, actions, mask = (x.to(device, non_blocking=True) for x in (state, actions, mask))
                with accelerator.accumulate(policy):
                    with accelerator.autocast():
                        predictions = policy(images, text, state, v, a)
                        loss = torch.stack([masked_loss(y, actions, mask)
                                            for y in predictions.values()]).mean()
                    accelerator.backward(loss)
                    update_loss += loss.detach() / args.grad_accum
                    if not accelerator.sync_gradients:
                        continue
                    norm = accelerator.clip_grad_norm_(model.parameters(), 1.0)
                    if not torch.isfinite(norm):
                        raise RuntimeError("Nonfinite gradient norm")
                    optimizer.step()
                step += 1
                if step % args.log_every == 0:
                    avg = accelerator.reduce(update_loss, reduction="mean")
                    if rank_id == 0:
                        seconds = time.monotonic() - update_start
                        loss_value = avg.item()
                        progress.set_postfix(loss=f"{loss_value:.4f}", refresh=False)
                        progress.write(json.dumps(dict(step=step, loss=loss_value, grad_norm=norm.item(),
                                              updates_per_s=(step-initial_step) / seconds,
                                              examples_per_s=(step-initial_step) * world * samples_per_rank /
                                              seconds)))
                progress.update(1)
                if step % args.save_every == 0:
                    save()
                if step >= args.steps:
                    break
            epoch, batch_offset = epoch + 1, 0
    save()
    if rank_id == 0:
        print(json.dumps(dict(step=step, stop="steps" if step >= args.steps else "wall_time",
                              elapsed_hours=(previous_seconds + time.monotonic() - start) / 3600,
                              checkpoint=str(path))), flush=True)


if __name__ == "__main__":
    main()
