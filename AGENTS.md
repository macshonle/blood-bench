# Agent Instructions for `blood-bench`

Read [STUDY.md](STUDY.md) before changing evaluation, training, serving, or documentation code. This file states the non-negotiable scientific and engineering invariants so automated contributors do not drift off course or invalidate active comparisons.

## 1. What this project is actually testing

`blood-bench` is a controlled study of **backprop-trained initial recurrent state (`S0`)**, a short syntax anchor (**`tiny_anchor`**, ~60 words), and **layer-disjoint LoRA (`D`)** on recurrent hybrid LLMs:

- **Dory 2.0 4B** (Looped Gated DeltaProduct: 11 GDP sites = 2,162,688 FP32 params / 8.25 MiB).
- **Nemotron 3 Nano 30B-A3B** (Mamba-2 + MoE + Attention: 23 Mamba-2 sites = 12,058,624 FP32 params / 46.00 MiB).

The five explicit claims (`C1`–`C5` in [STUDY.md](STUDY.md#1-research-questions-vision-and-exact-claims)) are:
1. **Learned context compression (`C1`):** Can `S0` distilled from a long manual (`TEACHER_MANUAL`, 44.5K tokens) + `tiny_anchor` (~146 tokens) beat frozen `tiny_anchor` and match or beat frozen `full_skill` (6.3K tokens) on held-out `eval` without paying long-context prefill costs?
2. **State–weight complementarity (`C2`):** Does jointly trained `s0_d_joint` (3.96M) beat parameter-matched `d_bridge_r8` (3.60M) on held-out `eval` `@1` and `@all`?
3. **Near-zero decode overhead (`C3`):** Does `S0` stay within ~0.1% of frozen cached-decode TPOT while enabling zero-merge hot-swap?
4. **Modular OpenCode separation (`C4`):** Can a frozen base handle Plan/general/controls without regression while domain `S0` (+ optional `D`) handles Blood Build?
5. **Cross-architecture transfer (`C5`):** Do Dory findings transfer to Nemotron 3 Nano?

Do not reframe Phase C (96 GB GPU) back to Dory `o+d` sweeps, do not collapse `S0` into prompt engineering, and do not add unrequested speculative heuristics to the benchmark tasks or grader.

## 2. Non-negotiable experimental invariants

- **Dense BF16 only for primary runs.** Never silently substitute a quantized checkpoint (such as `../dory2/model`) for dense BF16 (`../dory2/bf16` or HF BF16 weights). Quantization is explicitly deferred until primary hypotheses are resolved.
- **Pinned compiler required.** All authoritative Blood grading and `eval` runs require Blood **`v0.0.28` build `#43475fb3`**. Never pass `--allow-version-mismatch` for publishable or comparable evaluation runs.
- **Matched decoding and token budgets.** Primary evaluations use `seed=421` (for dev screening), `temperature=0.0`, `--max-tokens 2048`, and `K=4` loops on Dory. Never change harness code, prompts, or token limits mid-sweep without starting a new matched baseline.
- **Strict separation of splits and eras.**
  - Never mix retired `3e513d8` quantized/old-grader logs (`runs/luna_t24/`, `runs/dory_mlx_t24/`) or Wave 1 40-record logs with dense BF16 Phase A runs.
  - Keep `distill_v3_lang.jsonl` (language-only) and `distill_v3_mixed.jsonl` (with OpenCode edits) strictly separated.
  - Never modify `confirm8` or `eval` tasks to make them easier, and never tune on or leak `docs/confirm_v2.md` blind candidates.
- **Claim discipline.** Training KL/CE drops and TRAIN-split teacher-probe NLL gains are *diagnostics only*—never report them as held-out accuracy. Never claim pretraining non-exposure from release dates alone.

## 3. Engineering invariants

- **Pure `uv` workflow.** Run Python and tests exclusively through `uv` (`uv run pytest`, `uv run --extra cuda pytest`, `uv run --extra mlx ...`, `uv run blood-bench ...`). Never run bare `pip install` or rely on system Python.
- **16 GB CUDA 45K-token teacher prefill.** Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` when prefilling `runs/teacher_manual.md` in dense BF16 on 16 GB GPUs.
- **Nemotron-H 5.x boundaries.** Keep `enable_thinking=False` consistent across `nemotron_train.py` and `supervision.py`, and keep LoRA documentation honest (Attention + shared MoE/MLP `nn.Linear`, excluding fused 3D routed-expert parameters).
- **MLX / Torch serving parity.** `MLXDoryBackend` and `TorchDoryBackend` must both fail closed on missing files, kind mismatches, and non-finite tensors, and both must support `s0`, `s_offset`, `lora`, `bundle`, and `+`-joined `composite` specs identically.
- **Public repository hygiene.** Keep model weights, `*.safetensors`, `*.pt`, third-party source corpora, `vendor/blood/`, `runs/`, and local personal notes strictly outside Git. Never commit private or out-of-scope project references into tracked files.
