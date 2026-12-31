# Blood-Bench Study Plan: Recurrent State Offsets & Layer-Disjoint LoRA at Scale

**Status:** Active study plan (Dec 30, 2026)  
**License & Scope:** MIT-licensed public study (`blood-bench`); all reported results come strictly from fresh Blood `v0.0.28` and OpenCode experiments.  
**Target Language:** Blood `v0.0.28` (`anomalyco/blood`, MIT)  
**Primary Model Family:** NVIDIA recurrent hybrids — **Dory 2.0 4B** (`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`, Looped Gated DeltaProduct) and **Nemotron 3 Nano 30B-A3B** (`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`, Mamba-2 + MoE + Attention)  
**Frontier Reference:** `gpt-6-luna`  
**Optional Cross-Family Sub-Study (Nice-to-Have):** `Qwen/Qwen3.5-9B` or `Qwen/Qwen3.5-27B` (Gated DeltaNet)

---

## 1. Core Thesis & Research Questions

Because **Blood `v0.0.28`** is a newly released programming language with strict refinement types (`where`), typed effects (`needs` / `fails`), and static verification (`verify`), no current base model has known pretraining exposure to it. That makes Blood a clean low-contamination testbed for **parameter-efficient adaptation of recurrent hybrid LLMs**.

We evaluate two recurrent-state PEFT mechanisms alongside layer-disjoint LoRA (`D`):

- **`S0` (Initial Recurrent State, 2.16M FP32 state parameters (8.25 MiB) on Dory 4B):** Learned initial state injected at token $t=0$ of each recurrent layer (11 GDP layers on Dory 2.0 4B: `S0_SITES = (15, 17, 19, 22, 24, 26, 29, 31, 33, 36, 38)`, shape `(96, 32, 64)` FP32 = `2,162,688` floats; on Nemotron 3 Nano, Mamba-2 `ssm_states` of constant shape `(num_heads, head_dim, state_size)`). Subject to temporal decay as context grows.
- **`O` (`S_offset`, Non-Decaying Readout Offset, 2.16M FP32 state parameters (8.25 MiB) on Dory 4B):** Learned constant state offset added at readout ($(S_t + O) q_t$, or $(S_t + O) C_t$ in Mamba-2 notation), bypassing temporal decay across long prompts and multi-turn repair loops.
- **`D` (Layer-Disjoint LoRA):** Low-rank adapters restricted to **MLP and full-attention projections only**, preventing direct parameter interference with `O` / `S0` on the recurrent state layers.

### Vital Questions (Core Message — NVIDIA Hybrids)

1. **Zero-Contamination Language & Verification Compression:** Can a 2.16M FP32-parameter (8.25 MiB) `O_blood` state adapter trained in minutes on a single 16 GB RTX 4090 Laptop GPU compress Blood's ~4,700-token `SKILL.md` + stdlib conventions into a frozen **Dory 2.0 4B** model, raising `tiny_anchor` (`~150` prompt tokens) accuracy across syntax, static refinement proofs, and behavioral tests *and* eliminating the 2,048-token `<think>` exhaustion seen in Frozen `dory-k4-thinking`?
2. **Sequence-Length Scaling & Tiny-Anchor `S0` Persistence (Dory 2.0 4B on 96 GB):** Does `O_blood` remain non-decaying and complementary to layer-disjoint `D` as Blood multi-file context scales from **2k $\to$ 8k $\to$ 32k tokens** (and across loop depths $k \in \{1..4\}$)?
   - *Untested Tiny-Anchor Persistence Hypothesis (`{S0, O}` $\times$ `{no_anchor, tiny_anchor}`):* Can a ~60–150 token discrete `tiny_anchor` pinned in full-attention KV caches keep a decaying **`S0` fine-tune** active longer across multi-turn repair sessions and long contexts (by repeatedly aligning query vectors $q_t$ and recurrent updates with the Blood regime), narrowing the decay gap between `S0` and non-decaying `O`—and does that anchoring effect hold equally under Looped GDP (Dory 2.0) vs. uniform-decay Mamba-2 (Nemotron 3 Nano)?
3. **Base-Model & Architecture Scaling (Nemotron 3 Nano 30B-A3B on 96 GB):** How do `S0`, `O`, and layer-disjoint `O + D` transfer when scaling $7.5\times$ in total parameters from Dory 2.0 4B (Looped GDP) to **Nemotron 3 Nano 30B-A3B** (Mamba-2 + MoE)?
   - *Falsifiable Architectural Prediction:* Mamba-2 uses uniform scalar decay ($S_t = \alpha_t S_{t-1} + v_t k_t^\top$) without Gated DeltaProduct's targeted rank-1 key overwrite. Therefore, pure `S0` should wash out *faster* over long Blood repair loops in Nemotron 3 Nano than in Dory 2.0, making non-decaying **`O`** show an even wider margin over `S0` on Mamba-2.
4. **Harness vs. Language Double Dissociation:** When we add an OpenCode harness LoRA (`D_opencode`, trained on NVIDIA's non-Blood `nvidia/Nemotron-SFT-OpenCode-v1`), can we cleanly prove that `D_opencode` drives **harness/editing skill** while `O_blood` drives **Blood language mastery**—with zero confounder and clean composition?
5. **Two-Role Hot-Swapping (OpenCode `plan` $\to$ `build`):** On a single frozen base model, can we hot-swap a 2.16M FP32-parameter (8.25 MiB) **`O_plan`** state adapter for read-only architectural planning and **`O_blood` + `D_opencode`** for compiler-in-the-loop Blood implementation—and how does that compare to **Frontier `plan` (Luna) $\to$ Local `build` (Dory/Nemotron)**?

### Optional Sub-Study (Nice-to-Have, Secondary)

- **Cross-Family Generalization (`Qwen3.5-9B` / `27B`):** If RTX PRO 6000 compute remains after the Dory 4B and Nemotron 3 Nano 30B-A3B runs, run the core `O_blood` + `O_blood + D_opencode` check on Qwen3.5 (Gated DeltaNet) to confirm complementarity generalizes outside NVIDIA's model family.

---

## 2. Two-Track Benchmark Design

To keep comparisons strictly fair and transparent:

- **Track 1 — Apples-to-Apples (`full_skill` fixed prompt):** Hold `SKILL.md` fixed and swap only the model (`gpt-6-luna`, Frozen Dory 2.0 4B, Frozen Nemotron 3 Nano 30B-A3B).
- **Track 2 — "Suited-Up Local Stack":** Transparently pit frontier 1M-context scale (`gpt-6-luna`) against a frozen local base equipped with hot-swappable state adapters (`O_blood`, `O_plan`) and layer-disjoint LoRAs (`D_opencode`, plus optional `D_codebase` / `D_verify`). Report `pass@1`, `pass@all`, `edit_success_rate`, wall-clock latency, prompt tokens, and VRAM footprint side by side.

### Adapter Composition Menu (Track 2 Ablations)

- **`O_blood` (2.16M FP32 state parameters (8.25 MiB), recurrent layers):** Blood `v0.0.28` grammar, `SKILL.md`, `std.sig`/`pkg.sig`, and anti-Rust reflex suppression (`.` vs. `::`, `if` guards vs. `1..=3`, `match` vs. `.unwrap()`, `let` vs. `let mut`).
- **`D_opencode` (MLP + full-attention LoRA):** Surgical OpenCode tool-loop discipline (`read`, `grep`, `glob`, `edit` with exact `oldString`/`newString`, `shell blood check`/`test`) trained on `nvidia/Nemotron-SFT-OpenCode-v1`.
- **`O_plan` (2.16M FP32 state parameters (8.25 MiB), recurrent layers, hot-swapped for `plan` turns):** Read-only codebase scoping, problem decomposition, and pseudocode planning trained on `planning_and_task_structuring` + `agent_skills_question_tool` slices of `Nemotron-SFT-OpenCode-v1`, plus a concise summary of Blood's *capabilities* (`where`, `needs`/`fails`, `verify`).
- **Optional `D_codebase` (Real Blood Repo LoRA):** `anomalyco/blood` itself contains ~3.6–4.2M lines of MIT `.blood` code (`compiler/`, `std/`, and 109 files in `pkg/`, including `pkg/bsqlite` — a full SQLite 3 implementation in Blood — plus `pkg/http`, `pkg/sql`, and `pkg/verify`). Specializing a LoRA on `pkg/bsqlite` or `pkg/verify` (strictly disjoint from `eval`) tests realistic "onboarding onto a real Blood systems repo" workflows.
- **Optional `D_verify` (Refinement & Invariant LoRA):** Targets static verification (`where` predicates, interval-preserving arithmetic, `verify` blocks) for tasks that fail even after syntax is clean (e.g., `eval-bst-invariant`, `eval-percentage-clamp`).

### Overlapping vs. Layer-Disjoint `O + D` Interference Ablation

Directly compare two placement rules for `O_blood + D_opencode` on `blood-bench` (both Dory 2.0 4B and Nemotron 3 Nano 30B-A3B):
- **Naive Overlapping `O + D`:** LoRA (`D`) applied across all linear projections, including the recurrent state layers (GDP / Mamba-2) where `O_blood` sits.
- **Layer-Disjoint `O + D`:** `O_blood` strictly on the recurrent state layers; `D` strictly on **MLP and full-attention projections only**.

This cleanly tests—entirely on public Blood data—whether separating state offsets from weight LoRAs by layer type eliminates destructive interference while preserving complementary gains.

---

## 3. Task Suites & OpenCode-Exact Harness

### A. Full `blood-bench` Catalog (49 Tasks Across 3 Splits)

- **`train` (26 tasks: 20 core + 6 `ALGO_PSEUDOCODE`)**, **`eval` (15 dev/eval tasks: 8 core selectable via `--preset core8` + 6 `ALGO_PSEUDOCODE` + 1 supplemental precondition-propagation shadow task `eval-shadow-div-guard`)**, and **`confirm` (8 fresh untouched confirmation tasks, selectable via `--preset confirm8`)** — all compiler-verified via `blood check`, `blood map --sig 'bench_task.*'` public-interface verification, `blood test`, strict `contract_violation_static` negative refinement-rejection probes, forbidden-pattern checks where specified, and `0` 8-token overlaps between `train` and both `eval` and `confirm` (`check-overlap`).
- **Refinement & Paired Shadow Verification (`verify-shadow`):** `confirm` explicitly separates authoring refinements from English (`confirm-author-*`), static path-guard proofs (`confirm-guard-*`, forbidding `T(x)`/`T.check(x)`), recoverable `T.check(x)` (`confirm-check-rate-limit`), multi-layer typed effects (`confirm-effects-kv-positive`), and exhaustive FSM verification (`confirm-fsm-kiln`). Two tasks (`confirm-guard-slot-cap`, `confirm-guard-temp-band`) include paired refined vs. unrefined scaffolds (`verify-shadow`) that classify the *exact same* model-generated body into `both_pass`, `compiler_caught_bug`, `compiler_missed_bug`, `compiler_rejected_valid`, or `runtime_trap_both`.
- **Train-only distillation pack (`export-distill`):** 26 verified `train` tasks + 7 compiler-verified `ANTI_RUST_REPAIRS` (each verified by `blood-bench verify-repairs` to fail broken and pass fixed) + bundled `vendor/blood/examples/*.blood` programs (size-capped by `--max-example-chars`), plus `--repair-log <train_rollout.jsonl>` to convert failed `Split.TRAIN` attempts into masked multi-turn `compiler_repair` records (`mask_prior_assistant_turns=True`: broken draft + verbatim `blood check` diagnostic masked to 0 loss; verified fix unmasked; hard-refuses any `Split.EVAL` or `Split.CONFIRM` record). Every exported record (prompt and target) is scanned against all `eval` and `confirm` prompts, signatures, and reference solutions before writing, and prints its SHA-256 digest for provenance.

### B. Deep-Cut Pseudocode $\to$ Blood Suite (`TaskFamily.ALGO_PSEUDOCODE`, Verified 12/12 PASS)

Directly isolates **parametric algorithmic memory** from **Blood language mastery**, testing the practical *"Frontier `plan` designs deep algorithms in pseudocode $\to$ Local `build` writes verified Blood"* workflow:

| Split | Tasks (6 each) | Key Systems / Compression Properties |
|---|---|---|
| **`eval` (6)** | 1. **KMP Prefix Function & Search**<br>2. **Fenwick Tree (BIT)** (`PosIdx = u64 where self >= 1`, lowbit)<br>3. **Disjoint-Set Union** (path compression + `mut` call-site passing)<br>4. **Kahn's Topological Sort** (`Option<Vec<u64>>` cycle detection)<br>5. **Burrows-Wheeler Transform + Inverse (LF-mapping)**<br>6. **rANS (Range ANS) Encode/Decode** (static frequency table, `u64` renormalization) | Non-trivial `u64` indexing, `Vec<u8>` buffers, positive-frequency `where` tables, and airtight lossless round-trip tests (`decode(encode(x)) == x`) |
| **`train` (6)** | 1. **Extended Euclidean Algorithm (`egcd`)**<br>2. **Levenshtein Edit Distance** (2-row DP)<br>3. **Boyer-Moore-Horspool Search**<br>4. **Floyd-Warshall Shortest Paths**<br>5. **Move-to-Front + Delta Coding**<br>6. **LZ77 Sliding-Window Tokenize/Decode** | Disjoint byte-buffer, table-indexing, and DP idioms for distillation without leaking BWT, rANS, or any `eval` algorithm |

### C. OpenCode-Style Harness (`--harness opencode`)

Mirrors OpenCode's built-in tool palette for local (non-GPT) models:
- **`read`** (numbered lines, offset/limit), **`grep`**, **`glob`** for multi-file codebase discovery.
- **`edit`** (`path`, `oldString`, `newString` with exact unique match) and **`write`** (`path`, `content`). *(Note: OpenCode exposes `patch` for supported GPT models and `edit`/`write` for other models.)*
- **`shell`** (`blood --db .blood_store check` and `blood --db .blood_store test`, or `pytest`/`cargo test` for non-Blood tasks).
- **`skill`** (on-demand loading of `.opencode/skills/blood/SKILL.md`), directly contrasting Luna's ~4,700-token `skill` load against `O_blood` skipping `skill`.
- **Harness & Stage Metrics:** `pass@1`, `solved_within_k_repairs` (`pass@all`), per-stage pass/failure counts (`check_ok`, `interface_ok`, `test_ok`, `negative_rejects_ok`, `failure_stages`), `edit_success_rate` (fraction of `edit` calls matching uniquely on first attempt), tool turns to green, wall-clock latency, and real API prompt/completion tokens.

### D. Refinement Verification Without SMT (First-Class Experimental Outcome)

Blood `v0.0.28` performs compile-time refinement checking **without** a general-purpose SMT solver. Because its static checker relies on specialized literal and control-flow path reasoning, an LLM can write an algorithmically reasonable program yet fail to express it in a form the verifier can prove—making *learning a language's proof obligations* a stronger research question than syntax acquisition alone.

**Motivating 5-Outcome Calibration (`pub type Slot = u64 where self <= 31`, `cap_slot(x: u64) -> Slot`):**

| Generated Body | Refined (`-> Slot`) | Unrefined (`-> u64`) | Logged Shadow Regime (`verify-shadow`) |
|---|---|---|---|
| `if x <= 31 { x } else { 31 }` | Pass | Pass | `both_pass` (statically accepted & test-passing) |
| `if x <= 32 { x } else { 31 }` | Static reject | Compiles, fails test | `compiler_caught_bug` (refinement rejects a test-failing solution) |
| `std.num.min(x, 31)` | Static reject (`type_mismatch`) | Pass | `compiler_rejected_valid` (refinement rejects a test-passing solution) |
| `if x < 31 { x } else { 30 }` | Compiles, fails test | Compiles, fails test | `compiler_missed_bug` (satisfies refinement, violates full spec) |
| `Slot(x)` | Compiles, traps | Compiles, traps | `runtime_trap_both` (deferred runtime check traps on invalid input) |

- **Five Measured Refinement Capabilities (Liquid Types / LiquidHaskell lineage):** (A) **Refinement authoring** from English (`UserPort`, `Stride`, `Pct`); (B) **Static proof through control flow** forbidding runtime `T(x)`/`T.check(x)` (`Slot`, `Band`); (C) **Precondition propagation across function boundaries** (`eval-shadow-div-guard`: guard `d >= 1` before calling `divide(n, d: Positive)`); (D) **Recoverable dynamic validation** via `T.check(x)` (`Rate.check(raw)`); and (E) **Data-structure invariants** (`eval-sorted-insert` checking both non-decreasing order and multiset/duplicate preservation behaviorally rather than as an inductive LiquidHaskell theorem, plus `Window` and `BST`).
- **Three Separate Success Criteria (`@1` vs. `@final` in `.summary.json`):** `static_refinement_ok` (compiler accepts required refinement obligations without forbidden runtime constructors), `dynamic_safety_ok` (completes tests without traps or contract violations), and `functional_correctness_ok` (passes independent behavioral tests), plus their intersection—separating knowledge acquired during adaptation (`@1`) from responsiveness to verifier diagnostics (`@final`).
- **Live Paired Shadow Grading (Zero Extra Inference):** For every shadow-enabled task (`eval-shadow-div-guard`, `confirm-guard-slot-cap`, `confirm-guard-temp-band`), `evaluate_task` automatically extracts the model's function body, runs `grade_shadow_pair` alongside the primary static-proof score, distinguishes `contract_violation_static` vs. `type_mismatch` in `refined_error_kind`, and aggregates `shadow_regimes_at_1` and `shadow_regimes_final` in `.summary.json`.

---

## 4. NVIDIA OpenCode Dataset & 2x2 Double-Dissociation Control

### `nvidia/Nemotron-SFT-OpenCode-v1` Profile

- **License & Size:** CC BY 4.0, 459K synthetic multi-turn trajectories (~32.7 GB JSONL; GPT OSS 120B questions/skills, Qwen3-Coder-480B-A35B-Instruct trajectories).
- **6 Subsets (all train splits — no official withheld eval split):** `general` (90K, with/without `AGENTS.md`), `bash_only_tool` (97K), `bash_only_tool_skills` (96K), `question_tool` (76K), `agent_skills` (67K), `agent_skills_question_tool` (33K).
- **Built-in Taxonomy:** 22 `question_category` labels (including **`planning_and_task_structuring`**, `code_generation`, `code_explanation`, `reasoning`) and 3 `complexity_level` tiers (`beginner`, `intermediate`, `advanced`), covering mainstream languages (Python, JS/React, Rust, etc.) with **zero Blood**.
- **Known Headroom on Nemotron 3 Nano:** `OPENCODEBENCH` reports that `Nemotron-3-Nano-30B-A3B` scores low on OpenCode code editing, giving clean headroom (no ceiling saturation) for measuring `D_opencode` gains.

### Withheld Non-Blood Evaluation Strategy

Because `Nemotron-SFT-OpenCode-v1` has no official test split, we pair:
1. A **deterministic `uuid`-hash holdout** (500 trajectories excluded before sampling) for held-out NLL and tool-schema accuracy, **and**
2. An **executable 8–10 task Rust/Python OpenCode mini-suite** graded through the identical `--harness opencode` loop (`cargo test` / `pytest`). Using **Rust** alongside Python also gives a sharp contrast: `D_opencode` boosts Rust editing, while `O_blood` suppresses Rust reflexes *only* when plugged in for Blood.

### The 2x2 Double-Dissociation Matrix

Rules out the confounder *"maybe `Nemotron-SFT-OpenCode-v1` just made the model a better coder overall"*. Because unplugging `O_blood` restores the exact underlying weights by construction, the **empirical** non-Blood check in rows 3 and 4 measures *plugged-in* bleed (leaving `O_blood` active on Rust/Python) alongside architectural hot-swap reversibility:

| Config (Same Frozen Base) | Non-Blood OpenCode (Rust / Python, **all listed adapters active**) | `blood-bench` (Blood `v0.0.28`, `tiny_anchor`) | Isolated Claim |
|---|---|---|---|
| **1. Frozen Base** | Baseline $A_0$ | Baseline $B_0$ | Raw model on mainstream vs. novel language |
| **2. `+ D_opencode` only** (`Nemotron-SFT-OpenCode-v1`, non-Blood) | **Large gain** ($A_1 \gg A_0$) | **Small / modest gain** (better `edit` calls, still fails Blood syntax) | `D_opencode` transfers *harness discipline*, not Blood knowledge |
| **3. `+ O_blood` only** (2.16M FP32 state params, 8.25 MiB) | **Measured bleed** ($A_2 \le A_0$ while active; exact $A_0$ by construction when swapped out) | **Large gain** ($B_2 \gg B_0$) | `O_blood` specifically carries Blood `v0.0.28` mastery (and quantifies Rust-suppression bleed if left on) |
| **4. `+ O_blood + D_opencode`** (layer-disjoint) | **Measured bleed vs. $A_1$** (exact $A_1$ by construction when `O_blood` is swapped out) | **Best score** ($B_3 > B_2$ and $B_3 > B_1$) | True **complementarity** without destructive weight/state interference |

---

## 5. OpenCode Two-Role (`plan` $\to$ `build`) Ablation

1. **Frontier `plan` (`gpt-6-luna`) $\to$ Local `build` (`Dory/Nemotron + O_blood + D_opencode`):** Practical hybrid workflow (frontier architect writes pseudocode/plan, local adapted model emits verified Blood).
2. **Frozen Local `plan` $\to$ Local `build` (`+ O_blood + D_opencode`):** Unadapted local planner baseline.
3. **Adapted Local `plan` (`+ O_plan`, 2.16M FP32 params / 8.25 MiB) $\to$ Local `build` (`+ O_blood + D_opencode`):** Single frozen base in VRAM hot-swapping two 2.16M FP32-parameter (8.25 MiB) role adapters between `plan` and `build` turns—proving recurrent state-offset PEFT generalizes beyond Blood syntax.

---

## 6. Current Verified Baselines (`eval`, 8 tasks, `max-repairs=2`, Dec 30, 2026)

| Model (Frozen) | Mode | `pass@1` | `pass@all` | Total Model Time | Key Diagnostic |
|---|---|---:|---:|---:|---|
| `gpt-6-luna` | `full_skill` | 7/8 | 8/8 | 1.0 min | Single `@1` miss on `eval-percentage-clamp`, fixed at `R1` |
| `gpt-6-luna` | `tiny_anchor` | 5/8 | 7/8 | 1.2 min | Missed `eval-bst-invariant` across all 3 attempts |
| `dory-k4` | `full_skill` | 1/8 | 4/8 | 22.5 min | Primarily Rust-reflex syntax errors (`::`, `1..=3`, `.unwrap()`) |
| `dory-k4` | `tiny_anchor` | 2/8 | 2/8 | 9.5 min | Passed `eval-effects-clock-ttl`, `eval-verify-airlock` at `@1` |
| `dory-k4-thinking` | `tiny_anchor` | 2/8 | 3/8 | 63.4 min | Unlocked `eval-month-quarter` `@1`; 4 fails hit 2,048-token `<think>` cap (~233–255s/attempt) |

### `--harness opencode` Baselines (`eval`, `algo_pseudocode`, 6 tasks, `tiny_anchor`, `max-turns=8`, Dec 30–31, 2026)

| Model (Frozen) | Pass | `edits` | `skill` Loads | Avg Turns | Total Model Time | Key Diagnostic |
|---|---:|---:|---:|---:|---:|---|
| `gpt-6-luna` | 5/6 | 4/4 (100%) | 6/6 | 6.7 | 1.6 min | Single miss on `eval-algo-kmp` (`while k > 0 and ...` instead of `&&`) |
| `dory-k4` (local `blood-bench serve`) | 0/6 | 4/4 (100%) | 3/6 | 8.0 | 21.0 min | Two orthogonal failure modes: (1) `/workspace` path-escape `read` errors on 6/6 tasks burning 3–6 turns; (2) Rust-reflex syntax errors (`let mut`, `Vec::new()`, `as usize`) on all 5 tasks where code was written, even after loading `SKILL.md` |

*Note:* The Dec 30–31 baselines above were recorded before the grader-soundness hardening, `dory_server.py` thinking-tag parse fix, and OpenCode relative-path prompt clarification; frozen baselines (`dory-k4`, `dory-k4-thinking`, and `gpt-6-luna`) will be re-run under the hardened harness in Wave 1 before reporting adapter deltas.

---

## 7. Phased Execution & 120-Minute RTX PRO 6000 96GB Runbook

### Wave 1 — Initial Single-GPU Run (RTX 4090 Laptop 16 GB)

1. Catalog verified at **`49/49` PASS** (`26/26` `train`, `15/15` `eval`, `8/8` untouched `confirm`), `36/36` pytest passing, `9/9` `verify-shadow` regimes verified, `8/8` Rust/Python control tasks verified, and frozen SHA-256 train-only distillation pack in `runs/blood_v0_0_28_distill.jsonl` (+ optional `--repair-log` masked multi-turn compiler repairs from a Frozen `Split.TRAIN` rollout).
2. Capture the **zero-training `S0_snapshot` analytical baseline** (run `SKILL.md` once through frozen Dory 2.0 4B, snapshot final recurrent states into `S0`, drop the ~4,700-token prompt + attention KV cache, 0 gradient steps) and train the full Wave 1 adapter comparison via **top-$k$ raw-logit KL** (contrasted against hard-label CE) on a single 16 GB RTX 4090 Laptop GPU:
   - **Recurrent-state adapters:** `S0_blood` (2.16M FP32 params / 8.25 MiB), `O_blood` (2.16M FP32 params / 8.25 MiB), and joint **`S0_blood + O_blood`** (4.32M FP32 params / 16.5 MiB) — included explicitly so reviewers can see whether initial-state injection and non-decaying readout offsets compose additively or interfere.
   - **LoRA (`D`) baselines & layer-disjoint combinations:** standalone **`D_blood`** (layer-disjoint MLP + full-attention LoRA trained on the same Blood distillation pack) and layer-disjoint **`O_blood + D_blood`** (plus **`S0_blood + O_blood + D_blood`** if `S0 + O` outperforms `O` alone), isolating what recurrent-state offsets contribute beyond weight-space LoRA alone.
3. Evaluate `no_anchor` vs. `tiny_anchor` on `eval` (`15` tasks: `8` core + `6` `ALGO_PSEUDOCODE` + `eval-shadow-div-guard`) comparing Frozen vs. `S0_snapshot` vs. `S0_blood` vs. `O_blood` vs. `S0_blood + O_blood` vs. `D_blood` vs. `O_blood + D_blood` (testing the `tiny_anchor` `S0`-persistence hypothesis, `K1` vs. `K4` looped-depth adaptation, wall-clock time, and `<think>`/repair token reduction).
4. Release `blood-bench` v0.1 (MIT) with Wave 1 baselines and single-GPU adapter results.

### Wave 2 — 96 GB Scaling Run (120-Minute RTX PRO 6000 96GB Budget)

**Zero debugging on the 96 GB GPU:** Build and smoke-test the unified `uv` sweep runner locally on the 16 GB Laptop GPU first (2-step dry runs on Dory 4B + Mamba-2 state-hook unit tests + `Nemotron-SFT-OpenCode-v1` streaming slice loader).

| Window | Experiment | Priority | Why 96 GB VRAM Is Required |
|---|---|---|---|
| **0–15m** | Clone repo, parallel HF weight pull, 1-step sanity check | Required | Fast datacenter download |
| **15–50m** | **Dory 2.0 4B Sequence-Length Scaling, Tiny-Anchor Persistence & Placement Ablation** (`2k / 8k / 32k` Blood contexts: `{S0_blood, O_blood}` $\times$ `{no_anchor, tiny_anchor}`, naive overlapping `O + D` vs. layer-disjoint `O + D`) | **Core** | BF16 training through 32k multi-file Blood context OOMs on 16 GB |
| **50–95m** | **Nemotron 3 Nano 30B-A3B** (Track 1 baseline + Mamba-2 `S0_blood` vs. `O_blood` + 2x2 `O_blood` x `D_opencode` + `O_plan` check) | **Core** | 30B BF16 (~63 GB) / FP8 (~32 GB) + training headroom |
| **95–112m** | *Optional stretch:* **Qwen3.5-9B / 27B** (`O_blood` + `O_blood + D_opencode` cross-family check) | Nice-to-have | 27B BF16 (~54 GB); skip if Nemotron needs extra sweep steps |
| **112–120m** | Sync `.summary.json`, `.jsonl`, adapter `.safetensors`, and logs back; verify hashes; shut VM down | Required | Clean exit inside 120m |

### Wave 3 — Multi-Seed Confirmation, State-to-Weight Drain & Report Release

- Run **3-seed confirmation (`421` / `422` / `423`)** with seed-dependent per-epoch data shuffling (so zero-initialized `O` and `S0` adapters produce distinct training trajectories across seeds rather than identical repeats) on the headline Dory 4B and Nemotron 3 Nano 30B-A3B cells, evaluated once on the untouched **`confirm`** split (`--preset confirm8`, including paired shadow grading).
- **Optional State-to-Weight Consolidation (`O_blood` $\to$ `D_blood`):** Drain the champion `O_blood` readout offset into a rank-8 LoRA `D_blood` (at zero `O`/`S0`) via top-$k$ raw-logit KL—benchmarked against direct `SKILL.md` $\to$ `D_blood` KL and hard-label `D CE`—to test whether language and verification idioms consolidate into weights cleanly without syntax collapse or text drift, or remain uniquely suited to readout state offsets.
- Release `blood-bench` v0.2 alongside the full technical report.
