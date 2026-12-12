#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_PATH="${CONFIG_PATH:-${ROOT_DIR}/configs/rl.yaml}"
NUM_GPUS="${NUM_GPUS:-24}"

cd "${ROOT_DIR}"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"

python -m verl.trainer.main_ppo \
  --config-path="$(dirname "${CONFIG_PATH}")" \
  --config-name="$(basename "${CONFIG_PATH}" .yaml)" \
  trainer.n_gpus_per_node="${NUM_GPUS}" \
  trainer.total_training_steps=200
