"""Connect the user's DominoVLADataset to the looped VLA."""
import hashlib
import importlib
import sys
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Subset


def add_options(p, positive):
    p.add_argument("--loader", type=Path, default=Path("dataloaders/domino_vla_dataloader.py"),
                   help="path to your DOMINO VLA dataloader file")
    p.add_argument("--source", choices=["auto", "zip", "extracted"], default="auto")
    p.add_argument("--action-manifest", type=Path)
    p.add_argument("--num-frames", type=positive, default=8)
    p.add_argument("--frame-stride", type=positive, default=1)
    p.add_argument("--action-horizon", "--chunk", dest="chunk", type=positive, default=1)
    p.add_argument("--action-dim", type=positive)
    p.add_argument("--action-offset", type=int, default=0)
    p.add_argument("--caption-index", type=int, default=0)
    p.add_argument("--train-captions", default="seen")
    p.add_argument("--val-captions", default="unseen")
    p.add_argument("--image-size", type=positive, default=224)


def options(args):
    return dict(loader_path=str(args.loader.resolve()), source=args.source,
                action_manifest=str(args.action_manifest.resolve()) if args.action_manifest else None,
                num_frames=args.num_frames, frame_stride=args.frame_stride,
                action_horizon=args.chunk, action_dim=args.action_dim,
                action_offset=args.action_offset, caption_index=args.caption_index,
                train_captions=args.train_captions, val_captions=args.val_captions,
                image_size=args.image_size, seed=args.seed, max_demos=args.max_demos)


def build_data(root, split, config):
    cfg = dict(config)
    path = Path(cfg.pop("loader_path"))
    if not path.is_file() or path.suffix != ".py":
        raise ValueError(f"Pass --loader with the path to your dataloader .py file: {path}")
    # Make the sibling domino_dataloader module importable, including in workers.
    directory = str(path.parent)
    if directory not in sys.path:
        sys.path.insert(0, directory)
    loader = importlib.import_module(path.stem)
    if Path(loader.__file__).resolve() != path.resolve():
        raise ImportError(f"Another module shadows your dataloader: {loader.__file__}")
    seed, limit = cfg.pop("seed"), cfg.pop("max_demos")
    train_pool, val_pool = cfg.pop("train_captions"), cfg.pop("val_captions")
    image_size = cfg.pop("image_size")
    data = loader.DominoVLADataset(
        root=root, size=(image_size, image_size), training=split == "train",
        caption_pool=train_pool if split == "train" else val_pool, **cfg)
    ids = [r["episode_id"] for r in data.records]
    if len(ids) != len(data) or len(set(ids)) != len(ids):
        raise ValueError("Expected one unique record per DOMINO episode")
    order = sorted(range(len(ids)), key=lambda i: hashlib.sha256(
        f"{seed}:{ids[i]}".encode()).digest())
    order = order[:limit] if limit else order
    if len(order) < 2:
        raise ValueError("Need at least two labeled DOMINO episodes")
    n_val = max(1, len(order) // 10)
    manifest = cfg["action_manifest"]
    digest = hashlib.sha256(Path(manifest).read_bytes()).hexdigest() if manifest else None
    signature = hashlib.sha256(json.dumps(([ids[i] for i in order], digest)).encode()).hexdigest()
    indices = order[:n_val] if split == "val" else order[n_val:]
    batch_fn = ClipBatch(loader.domino_vla_collate_fn, image_size, cfg["num_frames"],
                         data.action_horizon, data.action_dim)
    return Subset(data, indices), batch_fn, signature


class ClipBatch:
    def __init__(self, collate, size, num_frames, horizon, action_dim):
        self.collate, self.size = collate, size
        self.num_frames, self.horizon, self.action_dim = num_frames, horizon, action_dim

    def __call__(self, samples):
        batch = self.collate(samples)
        actions = batch["actions"]
        if actions.shape != (len(samples), self.horizon, self.action_dim):
            raise ValueError(f"Unexpected action tensor shape: {actions.shape}")
        clips = batch["video"]
        if len(clips) != len(samples) or any(len(clip) != self.num_frames for clip in clips):
            raise ValueError("Expected a list of fixed-length PIL clips")
        images = tuple(self.tile(clip) for clip in clips)
        return (images, tuple(batch["instruction"]), actions.new_empty(len(samples), 0),
                actions, torch.ones(actions.shape[:2], dtype=torch.bool))

    def tile(self, clip):
        # One square image per example keeps the frozen OneVision image path and cost.
        columns = math.ceil(math.sqrt(len(clip)))
        rows = math.ceil(len(clip) / columns)
        tile = self.size // max(rows, columns)
        if tile < 1:
            raise ValueError("image-size is too small for the number of frames")
        canvas = Image.new("RGB", (self.size, self.size))
        for i, frame in enumerate(clip):
            if not isinstance(frame, Image.Image):
                raise TypeError("Expected PIL frames from DominoVLADataset")
            canvas.paste(frame.convert("RGB").resize((tile, tile), Image.Resampling.BILINEAR),
                         (i % columns * tile, i // columns * tile))
        return np.asarray(canvas)
