#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_PATH="${CONFIG_PATH:-${ROOT_DIR}/configs/sft.yaml}"
NUM_GPUS="${NUM_GPUS:-24}"
MASTER_PORT="${MASTER_PORT:-29500}"

cd "${ROOT_DIR}"

torchrun \
  --standalone \
  --nproc_per_node="${NUM_GPUS}" \
  --master_port="${MASTER_PORT}" \
  -m lmms_engine.launch.cli \
  config_yaml="${CONFIG_PATH}"
