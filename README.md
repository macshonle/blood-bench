# blood-bench

Compiler-graded benchmark for evaluating LLMs and PEFT-adapted recurrent hybrid models (**Dory 2.0 4B** and **Nemotron 3 Nano 30B-A3B**) against frontier references (e.g., `gpt-6-luna`) on **Blood** (`anomalyco/blood`), a December 2026 LLVM/Wasm systems language with refinement types (`where`), typed effects (`needs`/`provide`), exhaustive errors (`fails`/`catch`), and built-in property testing / model checking.

## Why Blood?

- **No known pretraining exposure to Blood:** Blood's first public release (`v0.0.19`) shipped December 22, 2026—after the pretraining cutoffs of current base models—while classic algorithmic and Rust-like syntax priors remain active, making Blood a clean testbed for language-specific adaptation.
- **Classic refinement-type lineage & 3-split isolation (49 tasks):**
  - `train` (`26` tasks: `20` core + `6` `ALGO_PSEUDOCODE`) for PEFT distillation (expanded to `467` verified train-only records in `distill_v2`).
  - `eval` (`15` tasks: `8` core + `6` `ALGO_PSEUDOCODE` + `eval-shadow-div-guard`) as the development/iteration evaluation set.
  - `confirm` (`8` fresh, untouched confirmation tasks—including 2 refinement-authoring tasks and 2 paired refined-vs-unrefined shadow-grading tasks) frozen prior to adapter training.
- **Deterministic compiler oracle:** Every task is graded by pinned `blood v0.0.28` (`blood check`, public signature inspection via `blood map --sig 'bench_task.*'`, `blood test`, and strict `contract_violation_static` negative refinement probes), with zero LLM-as-judge.
- **Paired refined vs. unrefined shadow grading (`verify-shadow`):** Grades the *exact same* model-generated function body under both refined (`-> Slot`) and unrefined (`-> u64`) scaffolds at zero extra inference cost, separating compiler-caught boundary bugs, compiler-missed functional bugs, unprovable valid code, and runtime traps.
- **OpenCode-exact multi-turn harnesses:** Includes both Build mode (`--harness opencode`: `read`, `grep`, `glob`, `edit`, `write`, `shell`, `skill`) and a deterministic multi-file Plan-mode benchmark (`run-plan`, read-only guardrails) alongside an 8-task Rust/Python non-Blood control suite (`control_tasks.py`).

## Strict `uv` Regime

All Python execution uses `uv` (never global `pip` or bare `python`):

```sh
uv sync --python 3.12 --extra mlx   # macOS Apple Silicon (or --extra cuda on Linux/Windows)
uv run pytest
uv run blood-bench preflight
uv run blood-bench verify-refs
uv run blood-bench verify-repairs
uv run blood-bench verify-shadow
uv run blood-bench verify-control
uv run blood-bench check-overlap
```

On Windows with WSL2 Blood evaluation (and native CUDA training/inference):

```sh
uv run blood-bench preflight --blood-cmd "wsl blood"
```

## Primary Experimental Arms

| Arm | Context | Purpose |
| --- | --- | --- |
| `gpt-6-luna` + `full_skill` | Official `SKILL.md` | Frontier reference with full language documentation |
| Frozen Base + `full_skill` | Official `SKILL.md` | Teacher / long-context local baseline |
| Frozen Base + `tiny_anchor` | ~60–150 token Blood syntax/keyword anchor | Tests discrete KV anchor alone |
| **`S0_blood`** (zero-init or `--init-s0`) + `no_anchor` / `tiny_anchor` | Interface-only or tiny anchor | Backprop-trained recurrent initial state (**2.16M / 8.25 MiB** Dory; **12.06M / 46.00 MiB** Nemotron; zero decode overhead) |
| **`D_blood` / `D_opencode_plan` / `D_opencode_build`** (layer-disjoint LoRA) | MLP + full-attention only (`recurrent_bridge` on Dory) | Anti-Rust reflex override, looped `k=4` stability, and hot-swappable OpenCode `plan` $\leftrightarrow$ `build` modes |
| **`S0_blood + D`** (layer-disjoint) + `tiny_anchor` | Tiny anchor + resident `S0_blood` + swappable `D` | Full hybrid PEFT stack combining prefix-memory with non-interfering weight adaptation |

See [`STUDY.md`](STUDY.md) for Wave 1 empirical results, spectral analysis, and the Phase A–D multi-machine roadmap.

## Installing & Pinning Blood

Install Blood natively on macOS Apple Silicon (or inside WSL2 on Windows):

```sh
curl -fsSL https://blood-lang.org/install.sh | sh
export PATH="$HOME/.blood/bin:$PATH"
blood --version
```

Record the pinned `blood --version` output (currently `v0.0.28`) and copy `skills/blood/SKILL.md` (and `examples/`) from `anomalyco/blood` into `vendor/blood/` (gitignored) before running live evaluations or exporting the frozen train-only distillation pack (`uv run blood-bench export-distill`, which prints the SHA-256 content hash).
