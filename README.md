# blood-bench

Blood-bench evaluates code generation, compiler-guided repair, read-only planning, and tool-assisted editing for **Blood** (`v0.0.28`, build `#43475fb3`), a programming language with refinement types, typed effects, and an executable test harness. It is designed to test whether backprop-trained initial recurrent states (`S0`), paired with a short syntax anchor (`tiny_anchor`) and layer-disjoint LoRA (`D`), can compress long domain manuals into small, low-latency, hot-swappable adapters on recurrent hybrid LLMs—specifically **Dory 2.0 4B** (Looped Gated DeltaProduct) and **Nemotron 3 Nano 30B-A3B** (Mamba-2 + MoE + Attention). Pretraining exposure for any checkpoint is unknown.

## Current status (Work in Progress — January 2, 2027)

Primary experiments run strictly in **dense BF16** (quantization is deferred until core hypotheses are settled). See [STUDY.md](STUDY.md) for full tables, exact claims, and pre-registered falsification criteria.

- **Completed:** Dense BF16 latency and distractor-retention pilot on Apple M1 Pro (`S0` within 0.06% of frozen cached-decode latency); deterministic `TEACHER_MANUAL` builder (44,506 Dory tokens, zero held-out overlap) and Mac BF16 TRAIN-split teacher probe (−24.06% NLL vs. `full_skill`, improving 21/26 tasks and 6/6 families); Razer RTX 4090 Phase A Step 1 training (`SKILL.md` teacher, all 7 checkpoints); Mac dense BF16 Frozen `eval` (`tiny_anchor`: 2/15 `@1`, 3/15 `@all`).
- **In progress:** Mac dense BF16 Frozen `eval` (`full_skill`); Razer RTX 4090 Phase A Step 2 training (`TEACHER_MANUAL` teacher: `s0_zero` and `d_bridge_r4` finished, `s0_d_joint` running, `d_bridge_r8` queued).
- **Next:** Held-out `eval` of Step 1 and Step 2 checkpoints on pinned `#43475fb3`, 2,048-token rerun of the 12-task `run-control` suite, and Phase C Nemotron 3 Nano transfer.

## What the suites measure

| Suite | Use |
|---|---|
| Blood train | 26 candidate tasks. Family screening retains 23 for the current packs |
| Blood eval | 15 development tasks, including six algorithms and a paired division task |
| Blood confirm8 | Eight previously observed tasks, retained for regression testing |
| Control | Six Python and six Rust Build tasks, including seven with held-back tests |
| Plan | Six Blood and six Python or Rust fixtures with executable reference patches and held-back tests |

All 23 Blood evaluation and confirmation tasks have public contracts checked from a separate namespace. The grader records unmeasured contracts and distinguishes failed, unrun, and inapplicable criteria. The three shadow pairs keep the submitted source in scope and change a designated type annotation. A passing result applies to the tests executed.

[STUDY.md](STUDY.md) documents the research questions, exact claims, live Phase A progress, and historical records. Baselines from earlier harnesses require new measurements before comparison. The [confirm_v2 design](docs/confirm_v2.md) awaits review.

## Local verification

Run all Python through `uv`. Install Blood **0.0.28 build #43475fb3** separately, and have Rust and Cargo available for the offline control and planning fixtures. The CLI accepts `--blood-cmd "wsl blood"` on commands that invoke Blood.

```sh
export PATH="$HOME/.blood/bin:$PATH"
uv sync --python 3.12
uv run blood-bench preflight
uv run pytest
uv run blood-bench verify-refs
uv run blood-bench verify-repairs
uv run blood-bench verify-shadow
uv run blood-bench verify-control
uv run blood-bench verify-plan
uv run blood-bench check-overlap
```

For local trainer, state, and serving tests, use `uv run --extra cuda pytest` with a compatible PyTorch build. The small fixtures can run on CPU. Native Hugging Face tests use a randomly initialized miniature Nemotron-H. CUDA kernels and full checkpoints need separate verification. MLX support is available through `--extra mlx`.

## Retention and latency

For direct or OpenCode evaluations, add `--distractor-tokens 2048` or `4096` to `blood-bench run`. The default of zero preserves the original prompt. See [the study protocol](STUDY.md#2-evaluation-protocol) for the paired arms and timing boundaries.

Use [measure_s0_decay.py](scripts/measure_s0_decay.py) to compare final-pass GDP states at the end of the prompt and score the fixed `train-prefix-sums` reference on the same cache. Positive NLL gain means `S0` improved reference likelihood on this TRAIN task. The logit comparison includes any influence retained in attention KV and cannot isolate that pathway.

```sh
uv run --with torch==2.7.1 --with numpy python scripts/measure_s0_decay.py --tiny
uv run --extra mlx python scripts/measure_s0_decay.py --backend mlx \
  --model-dir "$DORY_MODEL" --s0 "blood=$S0" --s0 "snapshot=$SNAPSHOT" \
  --out runs/s0_decay.json
```

MLX accepts dense and quantized checkpoints (primary study runs use dense BF16 only). Each adapter must declare `family=dory2` and `adapter_kind=s0` or `bundle`. Only the `s0.*` component of a bundle is used. The real-model defaults cover both prompt modes at 0, 256, 512, 1,024, 2,048, and 4,096 distractor tokens with four passes.

Run a synthetic CPU latency smoke test with `uv run --with torch --with numpy python scripts/bench_latency.py --tiny`. For measurements, supply trusted local dense weights and adapters. Use `--extra mlx` and `--backend mlx` for MLX.

```sh
uv run --extra cuda python scripts/bench_latency.py --backend torch \
  --model-dir "$DORY_MODEL" --s0 "$S0" --lora "$LORA" --out runs/latency.json
```

## Extended teacher context

Build the deterministic 44.5K-token teacher manual locally from `vendor/blood/` with the Dory BF16 tokenizer. The builder checks for held-out overlap before writing and reports section sizes and a SHA-256 digest.

```sh
uv run python scripts/build_teacher_manual.py --out runs/teacher_manual.md
```

For KL distillation, add `--teacher-manual runs/teacher_manual.md --teacher-cache runs/teacher_manual.pt` to `train-dory` or `train-nemotron`. Each teacher keeps its task instruction while student prompts and the locked pack stay unchanged. Use a separate cache for each model, manual, and training input configuration; a mismatched cache is rejected.

Dory's trainer accelerates long-context distillation without changing gradients:

- **Chunk-aligned multi-header teacher prefix grouping:** Groups records by shared instruction + manual prefix and prefills each prefix once per teacher pass (avoiding 87.4% of `lang` and 87.9% of `mixed` teacher tokens at 0.0 FP32 logit difference). On CUDA, base caches live in pinned host memory while each example uses its own device copy.
- **Frozen prelude caching:** Bypasses and caches frozen leading layers in host memory (up to 2 GiB; 1.124 GiB for 14 layers on `distill_v3_lang`, with automatic on-demand fallback on larger packs).
- **16 GB CUDA VRAM note:** Dense BF16 45K-token teacher prefill fits on a 16 GB GPU with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## Data and experiment boundaries

- The [v3 build recipe](scripts/distill_v3.md) lists local inputs and hashes. Run `uv run python scripts/build_distill_v3.py` to reproduce both locked packs. Trainers default to `runs/distill_v3_lang.jsonl`. Pass the mixed pack explicitly for the separate action intervention. The generic `export-distill` command produces a custom export.
- For non-Blood SFT, use `uv run --extra sft blood-bench export-opencode-sft --help`. Scan the same pinned sources with the same tokenizer, holdout settings, and budgets for both modes. Supply the Dory tokenizer JSON or a local Hugging Face tokenizer directory. The exporter rejects empty splits and missing action supervision. Never execute commands from upstream trajectories during ingestion.
- `run-plan` accepts `--builder-model`, `--builder-max-turns`, and `--out` to compare the same builder across four plan conditions. The companion `.paired.jsonl` stores plans, diffs, costs, and paired outcomes. The builder defaults to the planner endpoint. An explicitly separate endpoint receives no planner credentials.
- Run model-generated code and Build tools only inside an isolated environment. The temporary workspace is a staging directory; shell commands can access the host environment. The visible public regression tests and the held-back checks in this repository are unsuitable for a sealed confirmation study.
- The public MIT repository contains benchmark code, synthetic regression fixtures, recipes, and manifests. Keep third-party source material, local training inputs, produced data, logs, and weights outside Git. The language guide belongs at `vendor/blood/SKILL.md`.
