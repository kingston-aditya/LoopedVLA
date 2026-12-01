#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 2 ]]; then
  echo "Usage: bash train_pair.sh DATA_DIR RUN_DIR [shared train.py options]" >&2
  exit 2
fi
data=$1
out=$2
shift 2
for objective in final anytime; do
  resume=()
  if [[ -f "$out/$objective/last.pt" ]]; then
    resume=(--resume)
  fi
  torchrun --standalone --nproc-per-node=4 train.py \
    --data "$data" --out "$out/$objective" --objective "$objective" \
    --hours 4.5 "${resume[@]}" "$@"
done
