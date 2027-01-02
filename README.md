# blood-bench

Blood-bench evaluates code generation, compiler-guided repair, read-only planning and tool-assisted editing. It studies recurrent state and LoRA adapters for Dory and Nemotron. Blood's refinement types and effects supply compiler checks alongside executable behavioral tests. Pretraining exposure is unknown.

## What the suites measure

| Suite | Use |
|---|---|
| Blood train | 26 candidate tasks. Family screening retains 23 for the current packs |
| Blood eval | 15 development tasks, including six algorithms and a paired division task |
| Blood confirm8 | Eight previously observed tasks, retained for regression testing |
| Control | Six Python and six Rust Build tasks, including seven with held-back tests |
| Plan | Six Blood and six Python or Rust fixtures with executable reference patches and held-back tests |

All 23 Blood evaluation and confirmation tasks have public contracts checked from a separate namespace. The grader records unmeasured contracts and distinguishes failed, unrun and inapplicable criteria. The three shadow pairs keep the submitted source in scope and change a designated type annotation. A passing result applies to the tests executed.

[STUDY.md](STUDY.md) reconciles the historical records. Baselines from earlier harnesses require new measurements before comparison. The [confirm_v2 design](docs/confirm_v2.md) awaits review.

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

For local trainer, state and serving tests, use `uv run --extra cuda pytest` with a compatible PyTorch build. The small fixtures can run on CPU. Native Hugging Face tests use a randomly initialized miniature Nemotron-H. CUDA kernels and full checkpoints need separate verification. MLX support is available through `--extra mlx`.

## Retention and latency

For direct or OpenCode evaluations, add `--distractor-tokens 2048` or `4096` to `blood-bench run`. The default of zero preserves the original prompt. See [the study protocol](STUDY.md#2-evaluation-protocol) for the paired arms and timing boundaries.

Use [measure_s0_decay.py](scripts/measure_s0_decay.py) to compare final-pass GDP states at the end of the prompt and score the fixed `train-prefix-sums` reference on the same cache. Positive NLL gain means S0 improved reference likelihood on this TRAIN task. The logit comparison includes any influence retained in attention KV and cannot isolate that pathway.

```sh
uv run --with torch==2.7.1 --with numpy python scripts/measure_s0_decay.py --tiny
uv run --extra mlx python scripts/measure_s0_decay.py --backend mlx \
  --model-dir "$DORY_MODEL" --s0 "blood=$S0" --s0 "snapshot=$SNAPSHOT" \
  --out runs/s0_decay.json
```

MLX accepts dense and quantized checkpoints. Each adapter must declare `family=dory2` and `adapter_kind=s0` or `bundle`. Only the `s0.*` component of a bundle is used. The real-model defaults cover both prompt modes at 0, 256, 512, 1,024, 2,048 and 4,096 distractor tokens with four passes.

Run a synthetic CPU latency smoke test with `uv run --with torch --with numpy python scripts/bench_latency.py --tiny`. For measurements, supply trusted local dense weights and adapters. Use `--extra mlx` and `--backend mlx` for MLX.

```sh
uv run --extra cuda python scripts/bench_latency.py --backend torch \
  --model-dir "$DORY_MODEL" --s0 "$S0" --lora "$LORA" --out runs/latency.json
```

## Extended teacher context

Build the manual locally from `vendor/blood/` with the Dory BF16 tokenizer. The builder checks for held-out overlap before writing and reports section sizes and a SHA-256 digest.

```sh
uv run python scripts/build_teacher_manual.py --out runs/teacher_manual.md
```

For KL distillation, add `--teacher-manual runs/teacher_manual.md --teacher-cache runs/teacher_manual.pt` to `train-dory` or `train-nemotron`. Each teacher keeps its task instruction. Student prompts and the locked pack stay unchanged. Use a separate cache for each model, manual and training input configuration. A mismatched cache is rejected.

Dory prefills a shared prompt prefix of at least 64 tokens once per teacher pass over the pack. On CUDA the base cache lives in host memory while each example uses its own device copy. Mixed instruction or tool formats can shorten the common prefix.

## Data and experiment boundaries

- The [v3 build recipe](scripts/distill_v3.md) lists local inputs and hashes. Run `uv run python scripts/build_distill_v3.py` to reproduce both locked packs. Trainers default to `runs/distill_v3_lang.jsonl`. Pass the mixed pack explicitly for the separate action intervention. The generic `export-distill` command produces a custom export.
- For non-Blood SFT, use `uv run --extra sft blood-bench export-opencode-sft --help`. Scan the same pinned sources with the same tokenizer, holdout settings and budgets for both modes. Supply the Dory tokenizer JSON or a local Hugging Face tokenizer directory. The exporter rejects empty splits and missing action supervision. Never execute commands from upstream trajectories during ingestion.
- `run-plan` accepts `--builder-model`, `--builder-max-turns` and `--out` to compare the same builder across four plan conditions. The companion `.paired.jsonl` stores plans, diffs, costs and paired outcomes. The builder defaults to the planner endpoint. An explicitly separate endpoint receives no planner credentials.
- Run model-generated code and Build tools only inside an isolated environment. The temporary workspace is a staging directory. Shell commands can access the host environment. The visible public regression tests and the held-back checks in this repository are unsuitable for a sealed confirmation study.
- The public MIT repository contains benchmark code, synthetic regression fixtures, recipes and manifests. Keep third-party source material, local training inputs, produced data, logs and weights outside Git. The language guide belongs at `vendor/blood/SKILL.md`.
