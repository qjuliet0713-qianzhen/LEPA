#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 4 ]]; then
  echo "Usage: $0 DATASET STAGE [SEED] [DEVICE]" >&2
  echo "STAGE is one of: pretrain, prepare, call, train, run" >&2
  exit 2
fi

dataset=$1
stage=$2
seed=${3:-1}
device=${4:-auto}

if [[ "$stage" == "pretrain" ]]; then
  python -m lepa pretrain \
    --dataset "$dataset" \
    --seed "$seed" \
    --device "$device"
else
  python -m lepa align \
    --stage "$stage" \
    --dataset "$dataset" \
    --seed "$seed" \
    --device "$device"
fi

