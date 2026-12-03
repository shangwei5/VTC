#!/usr/bin/env bash
# Usage: bash run_train_vtc.sh <gpu_id> [config]
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${1:?Usage: bash run_train_vtc.sh <gpu_id> [config]}"
export NO_ALBUMENTATIONS_UPDATE=1
python train_vtc.py --config "${2:-options/train_vtc.json}"
