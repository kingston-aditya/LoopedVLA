# Looped VLA with DominoVLADataset

The trainer and offline evaluator import your `DominoVLADataset` and call your `domino_vla_collate_fn`. Keep your two dataloader files in your existing checkout. This package contains the model, adapter, trainer, evaluator, and four-rank launcher.

Each observation contains the first `--num-frames` of an episode at `--frame-stride` spacing, using the frame indices chosen by your loader. The adapter arranges the PIL frames chronologically, left to right and then top to bottom, in one square RGB image. This preserves the frozen OneVision single-image path and keeps visual compute approximately independent of prefix length at fixed image size. Longer prefixes produce smaller tiles. The model uses the clip and instruction as inputs. Your loader does not provide proprioception, so the action head has no state projection in these checkpoints.

The trainer reads the aligned action tensor directly from the loader. It uses the loader's action dimension and horizon, with no extra shift or chunk padding. All targets supplied by the loader are supervised. Defaults match your loader, including 8 frames, stride 1, one target step, and offset 0. Native HDF5 defaults to 14 action dimensions and a JSONL manifest defaults to 7. Explicitly set `--action-dim` when the label format requires a different width. For multi-step targets, increase `--action-horizon`. The loader will raise if a native episode is too short or a manifest row disagrees with the frame or action shape.

## Install and import

Install `requirements.txt` in your PyTorch environment and install your dataloader's video decoder. Keep `domino_vla_dataloader.py` and `domino_dataloader.py` in the same folder. Pass the path to `domino_vla_dataloader.py` with `--loader`. If both files are in `dataloaders/` inside this project, you can omit that flag.

## Train and evaluate

Run from this package's directory. Replace the example loader path with your file's location.

```bash
DATA=/bucket/YamadaU/asarkar/DOMINO/dataset/
LOADER=/path/to/dataloaders/domino_vla_dataloader.py

# Small CPU integration run with your real loader
python train.py --data "$DATA" --loader "$LOADER" --source zip --out runs/loader-smoke \
  --objective anytime --batch 2 --workers 0 --steps 2 --tiny

# Pretrained four-A100 pilot for both objectives
bash train_pair.sh "$DATA" runs/pilot --loader "$LOADER" --source zip --steps 100 \
  --num-frames 8 --frame-stride 1 --action-horizon 1 --action-offset 0 \
  --batch 2 --grad-accum 2

# Offline nine-pair sweep
python evaluate.py --data "$DATA" --checkpoint runs/pilot/anytime/last.pt \
  --output runs/pilot/anytime/offline.json
```

Add `--action-manifest /path/to/actions.jsonl` to training to use manifested labels. Evaluation reloads the loader settings from the checkpoint. If the files move, pass `--loader` or `--action-manifest` to evaluation with the new paths.

The trainer hashes episode IDs for a reproducible train/validation split, after the loader applies its label selection. Validation uses whole held-out episodes and the configured `unseen` caption pool. Change the pools with `--train-captions` and `--val-captions` when needed. The final-depth and anytime objectives share the split and maximum depth. The launcher uses Accelerate with four GPU processes and BF16. It has a 4.5-hour budget per objective. Measure throughput in the pilot before selecting the matched full-run step cap.

The effective batch is `--batch × GPU count × --grad-accum`. With four GPUs, `--batch 2 --grad-accum 2` gives 16 examples per optimizer update. Step limits, logging, and checkpoint intervals count optimizer updates. The default accumulation is 1.

Repeat the launcher command with the same output directory and arguments to resume. Use fresh directories for this dataset interface. Checkpoints from the earlier single-frame, proprioceptive trainer use a different model input and split. This package evaluates fixed prefixes offline. A closed-loop simulator would need to supply a matching frame history and execute actions compatible with the chosen label representation.
