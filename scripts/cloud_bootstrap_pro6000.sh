#!/usr/bin/env bash
# Turnkey Ubuntu 24.04 x86_64 bootstrap for the 120-minute RTX PRO 6000 96GB Wave 2 runbook.
# Usage:
#   bash scripts/cloud_bootstrap_pro6000.sh [REPO_DIR]
#
# Designed for zero debugging on rented cloud GPUs:
# 1. Installs Ubuntu Python 3.12 headers (`python3.12-dev` for Triton CUDA driver compilation) + tmux.
# 2. Verifies GPU, CUDA PyTorch wheel, and pinned Blood v0.0.28 compiler.
# 3. Installs `flash-linear-attention`, `fla-core`, and `einops` with `--no-deps` so the host CUDA PyTorch wheel is untouched.
# 4. Runs full `uv run pytest` (all 50+ tests on CUDA + FLA) before launching any training.
# 5. Exports the verified 40-record train-only Blood distillation pack and prints Wave 2 launch commands.

set -euo pipefail

REPO_DIR="${1:-$HOME/blood-bench}"
BLOOD_VERSION_EXPECTED="0.0.28"

echo "=== [1/6] System headers & GPU check ==="
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
if command -v apt-get >/dev/null 2>&1; then
  sudo apt-get update -qq
  sudo apt-get install -y -qq python3.12-dev build-essential tmux git curl jq
fi

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "=== [2/6] Clone / update blood-bench ==="
if [ ! -d "$REPO_DIR/.git" ]; then
  git clone https://github.com/macshonle/blood-bench.git "$REPO_DIR"
fi
cd "$REPO_DIR"
git pull --ff-only
git log -1 --oneline

echo "=== [3/6] Sync venv & install FLA (--no-deps to preserve CUDA PyTorch) ==="
uv sync
uv pip install --no-deps flash-linear-attention fla-core einops
uv run python -c "
import torch, einops, triton, fla
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))
print('FLA:', fla.__file__)
"

echo "=== [4/6] Verify pinned Blood v${BLOOD_VERSION_EXPECTED} ==="
export PATH="$HOME/.blood/bin:$PATH"
if ! command -v blood >/dev/null 2>&1; then
  echo "ERROR: 'blood' not found in PATH or ~/.blood/bin." >&2
  echo "Install pinned Blood v${BLOOD_VERSION_EXPECTED} (anomalyco/blood) and vendor/blood/SKILL.md before continuing." >&2
  exit 1
fi
uv run blood-bench preflight

echo "=== [5/6] Run full CUDA + FLA test suite ==="
uv run pytest -v

echo "=== [6/6] Export verified train-only distillation pack ==="
if [ -f "vendor/blood/SKILL.md" ]; then
  uv run blood-bench export-distill \
    --skill-path vendor/blood/SKILL.md \
    --examples-dir vendor/blood/examples \
    --out runs/blood_v0_0_28_distill.jsonl
else
  echo "WARN: vendor/blood/SKILL.md missing; stage pinned Blood skill + examples before training."
fi

cat <<'EOF'

=== Bootstrap Complete (RTX PRO 6000 96GB Ready) ===
Next Wave 2 commands (run inside tmux):
  1. Dory 2.0 4B long-context / overlapping-vs-disjoint O+D ablation:
     uv run blood-bench train-dory --model-dir nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 \
       --arm o+d --lora-placement disjoint --out runs/wave2/dory_o_d_disjoint.safetensors
     uv run blood-bench train-dory --model-dir nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 \
       --arm o+d --lora-placement all --out runs/wave2/dory_o_d_overlap.safetensors

  2. Stream non-Blood OpenCode SFT slices (deterministic UUID-hash holdout):
     uv run blood-bench export-opencode-sft --slice opencode_build --max-train 2000 --max-holdout 500 \
       --train-out runs/wave2/opencode_build_train.jsonl --holdout-out runs/wave2/opencode_build_holdout.jsonl
     uv run blood-bench export-opencode-sft --slice opencode_plan --max-train 1000 --max-holdout 250 \
       --train-out runs/wave2/opencode_plan_train.jsonl --holdout-out runs/wave2/opencode_plan_holdout.jsonl

  3. Before terminating the VM (Minute 112-120), archive & hash all results:
     tar -czf ~/wave2_results_$(date -u +%Y%m%dT%H%M%SZ).tar.gz runs/
     sha256sum ~/wave2_results_*.tar.gz
EOF
