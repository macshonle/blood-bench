#!/usr/bin/env bash
# Turnkey Ubuntu 24.04 x86_64 bootstrap for the 120-minute 96 GB GPU Phase C
# (Nemotron 3 Nano 30B-A3B) runbook in STUDY.md Section 7.
#
# Usage:
#   bash scripts/cloud_bootstrap_pro6000.sh [REPO_DIR]
#
# Pre-flight checklist:
# 1. Installs Python 3.12 headers (`python3.12-dev`) + build tools + tmux.
# 2. Syncs the `uv` environment with `--extra cuda` and verifies CUDA PyTorch.
# 3. Verifies pinned Blood v0.0.28 (#43475fb3) via `blood-bench preflight`.
# 4. Runs `uv run --extra cuda pytest` before burning GPU minutes on training.
# 5. Verifies locked v3 packs (`runs/distill_v3_lang.jsonl`) and prints the
#    5-cell Phase C Nemotron 3 Nano decisive matrix from STUDY.md Section 7.

set -euo pipefail

REPO_DIR="${1:-$HOME/blood-bench}"
BLOOD_VERSION_EXPECTED="0.0.28 (#43475fb3)"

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

echo "=== [3/6] Sync uv CUDA environment ==="
uv sync --python 3.12 --extra cuda
uv run --extra cuda python -c "
import torch, transformers
print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))
print('Transformers:', transformers.__version__)
"

echo "=== [4/6] Verify pinned Blood v${BLOOD_VERSION_EXPECTED} ==="
export PATH="$HOME/.blood/bin:$PATH"
if ! command -v blood >/dev/null 2>&1; then
  echo "ERROR: 'blood' not found in PATH or ~/.blood/bin." >&2
  echo "Install pinned Blood v${BLOOD_VERSION_EXPECTED} and vendor/blood/SKILL.md before continuing." >&2
  exit 1
fi
uv run blood-bench preflight

echo "=== [5/6] Run CUDA test suite ==="
uv run --extra cuda pytest -q

echo "=== [6/6] Verify locked v3 training packs ==="
uv run blood-bench check-overlap --pack runs/distill_v3_lang.jsonl --pack runs/distill_v3_mixed.jsonl

cat <<'EOF'

=== Bootstrap Complete (96 GB GPU Phase C Ready) ===
Follow STUDY.md Section 7 (Minimum decisive Nano matrix, dense BF16, seed 421, enable_thinking=False):
  Cell 1: Frozen Nemotron 3 Nano 30B-A3B baseline on eval (direct, tiny_anchor, --max-tokens 2048)
  Cell 2: s0_snapshot
     uv run --extra cuda blood-bench train-nemotron \
       --arm s0_snapshot --out runs/phase_c/nano_s0_snapshot.safetensors
  Cell 3: s0_blood (warm-started from Cell 2 snapshot, KL distillation)
     uv run --extra cuda blood-bench train-nemotron \
       --arm s0 --init-s0 runs/phase_c/nano_s0_snapshot.safetensors \
       --teacher-cache runs/phase_c/nano_teacher_cache.pt \
       --out runs/phase_c/nano_s0_blood.safetensors
  Cell 4: d_blood (disjoint Attention + shared MoE/MLP LoRA)
     uv run --extra cuda blood-bench train-nemotron \
       --arm d --lora-placement disjoint \
       --teacher-cache runs/phase_c/nano_teacher_cache.pt \
       --out runs/phase_c/nano_d_blood.safetensors
  Cell 5: s0+d_blood (joint training from Cell 2 snapshot, matched updates)
     uv run --extra cuda blood-bench train-nemotron \
       --arm s0+d --init-s0 runs/phase_c/nano_s0_snapshot.safetensors \
       --lora-placement disjoint \
       --teacher-cache runs/phase_c/nano_teacher_cache.pt \
       --out runs/phase_c/nano_s0_d_blood.safetensors

Before terminating the VM (Minute 112-120), archive & hash all results:
  tar -czf ~/phase_c_results_$(date -u +%Y%m%dT%H%M%SZ).tar.gz runs/phase_c/
  sha256sum ~/phase_c_results_*.tar.gz
EOF
