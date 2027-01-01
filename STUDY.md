# Blood-Bench Study Plan: Backprop `S0` Prefix-Memory & Layer-Disjoint LoRA at Scale

**Status:** Active study plan (Updated Jan 1, 2027 — Wave 1 complete; Phase A–D roadmap active)  
**License & Scope:** MIT-licensed public study (`blood-bench`); all reported results come strictly from fresh Blood `v0.0.28` and OpenCode experiments.  
**Target Language:** Blood `v0.0.28` (`anomalyco/blood`, MIT, pinned build `#43475fb3`)  
**Primary Model Family:** NVIDIA recurrent hybrids — **Dory 2.0 4B** (`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`, Looped Gated DeltaProduct) and **Nemotron 3 Nano 30B-A3B** (`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`, Mamba-2 + MoE + Attention)  
**Frontier Reference:** `gpt-6-luna`  
**Future Work (Deferred):** Low-rank `S0` compression, alternative anchor-token strategies, and optional cross-family `Qwen3.5-9B`/`27B` checks.

---

## 1. Core Thesis & Division of Labor

Because **Blood `v0.0.28`** is a newly released systems language with refinement types (`where`), typed effects (`needs`/`fails`), and static verification (`verify`), no current base model has pretraining exposure to it—while strong Rust and Python coding priors remain active. That makes Blood a clean, low-contamination testbed for **parameter-efficient adaptation of recurrent hybrid LLMs**.

Wave 1 empirical results and spectral analysis sharpened our architecture into a clean **three-part division of labor** (`tiny_anchor + S0 + D`):

1. **`S0` — Backprop-Trained Initial Recurrent State (PrefixMemory-Tuning):**
   - **2.16M FP32 state parameters (8.25 MiB)** on Dory 2.0 4B (11 GDP sites, shape `(96, 32, 64)`) and **12.06M FP32 state parameters (46.00 MiB)** on Nemotron 3 Nano 30B-A3B (23 Mamba-2 sites).
   - Injected once at token $t=0$ with **zero per-token decoding overhead** (matching frozen throughput) and **zero modification to frozen MLP/attention weights** (acting as a strong structural regularizer in low-data regimes).
   - Can be trained from zero or **warm-started (`--init-s0`)** from a zero-gradient forward snapshot of `SKILL.md` (or an expanded "Director's Cut" `SKILL.md`), then aligned and refined via backprop.
   - **Role:** Carries *contextual framing and language semantics* (what language/domain we are operating in), replacing thousands of `SKILL.md` prefill tokens.

2. **`tiny_anchor` — Discrete Token-Space Keys (~60–150 tokens):**
   - Fixed-size recurrent states face an information-theoretic capacity ceiling and gradual decay over long rollouts.
   - A compact discrete anchor pinned in full-attention KV caches gives attention heads crisp, zero-decay keys to align queries with the learned `S0` regime. Wave 1 already confirmed additive synergy: Frozen `no_anchor` (`0/15`) $\to$ `tiny_anchor` alone (`3/15`) vs. `s0_blood` alone (`3/15`) $\to$ **`s0_blood + tiny_anchor` (`5/15`, beating Frozen `full_skill` `4/15`)**.

3. **`D` — Layer-Disjoint LoRA (MLP + Full Attention Only):**
   - Strictly excluded from recurrent state layers (GDP / Mamba-2) so `S0` and `D` never compete for the same parameters.
   - On Dory 2.0 4B, our primary placement is **`recurrent_bridge`** (`layers 12..38`, 40 targets: prelude handoff `12:A, 13:F` + 24 looped layers `14..37` + coda entry `38:F`; **1.80M FP32 params / 6.88 MiB at `r=4`**, **3.60M / 13.75 MiB at `r=8`**), gaining $4\times$ depth reuse per parameter inside the looped block and stabilizing `k=4` passes.
   - **Role:** Overrides entrenched pretrained priors (breaking Rust-syntax fallback reflexes like `::`, `let mut`, `.unwrap()`) and provides **hot-swappable behavioral modes** (`D_opencode_plan` $\leftrightarrow$ `D_opencode_build`) while `S0_blood` stays resident.

*(Secondary ablation — **`O` / `S_offset`**):* Wave 1 showed that un-gated additive readout offsets (`(S_t + O) q_t`) degraded Dory 2.0 4B (`1/15` vs. `s0_blood`'s `5/15`, exhibiting flat high-rank noise `erank=17.55/32` across all sites). We therefore drop `O` from Dory's main track and retain a single targeted `O` ablation on **Nemotron 3 Nano** to test whether Mamba-2's uniform scalar decay behaves differently from Dory's targeted GDP overwrites.

### Core Research Questions

1. **Data-Scale & Warm-Start `S0 + D` Scaling (Dory 2.0 4B on `distill_v2`):** Moving from the 40-record Wave 1 pack (`9,389` target tokens) to the 467-record `distill_v2` pack (~16× more target tokens), how far do `s0_blood` (zero-init vs. `--init-s0` from `s0_snapshot`), `d_bridge_r4`, and `s0+d_bridge` climb—especially on the 6 unsolved `ALGO_PSEUDOCODE` tasks and looped-depth stability (`k=1..4`)?
2. **State-Capacity Scaling & "Director's Cut" `SKILL.md` (8.25 MiB vs. 46.00 MiB):** Measured via `scripts/inspect_s0.py` (per-head effective rank `erank` and `k90`), how does `S0` rank utilization scale from 40 to 467 records on Dory (8.25 MiB) vs. Nemotron 3 Nano (46.00 MiB)—and does a much richer "Director's Cut" `SKILL.md` (synthesized manual + examples + effect/refinement idioms, 0 overlap with `eval`/`confirm`) unlock Nemotron's 5.6× larger state capacity?
3. **Architecture Transfer (Looped GDP vs. Mamba-2 + MoE):** How do `S0_blood`, `D_blood`, `S0_blood + D_blood`, and a targeted `O_blood` check transfer when scaling $7.5\times$ in total parameters from Dory 2.0 4B to Nemotron 3 Nano 30B-A3B?
4. **Harness vs. Language 2×2 Double Dissociation:** Using `nvidia/Nemotron-SFT-OpenCode-v1` (zero Blood), can we prove that `D_opencode_build` drives *OpenCode harness/editing skill* (lifting both Dory and out-of-the-box Nemotron on Rust/Python and Blood), while `S0_blood` drives *Blood language mastery*—with clean, non-interfering composition?
5. **Swappable OpenCode `plan` $\leftrightarrow$ `build` PEFTs:** Keeping `S0_blood` resident on a single frozen base model, can hot-swapping **`D_opencode_plan`** (read-only multi-file exploration and structured planning) and **`D_opencode_build`** (surgical `edit` + compiler-in-the-loop repair) beat out-of-the-box Nemotron and close the gap toward Frontier `plan` (`gpt-6-luna`) $\to$ Local `build`?

---

## 2. Two-Track Benchmark Design

- **Track 1 — Apples-to-Apples (`full_skill` fixed prompt):** Hold `SKILL.md` fixed and swap only the base model (`gpt-6-luna`, Frozen Dory 2.0 4B, Frozen Nemotron 3 Nano 30B-A3B).
- **Track 2 — "Suited-Up Local Stack":** Compare frontier scale (`gpt-6-luna`) against a single frozen local base equipped with `S0_blood` + `tiny_anchor` and hot-swappable layer-disjoint LoRAs (`D_blood`, `D_opencode_plan`, `D_opencode_build`). Report `pass@1`, `pass@all`, `edit_success_rate`, `plan_score`, wall-clock latency, throughput (`tok/s`), prompt tokens, and VRAM footprint side by side.

### Adapter Composition Menu (Track 2)

| Adapter | Placement & Size (FP32) | Role |
|---|---|---|
| **`S0_blood`** | Recurrent $t=0$ state: **2.16M (8.25 MiB)** Dory / **12.06M (46.00 MiB)** Nemotron | Blood `v0.0.28` semantics, effects, refinements, and compiler-repair responsiveness (zero decode overhead) |
| **`D_blood`** | Layer-disjoint MLP + Attn (`recurrent_bridge, r=4`: **1.80M / 6.88 MiB** on Dory; `r=8`: **3.60M / 13.75 MiB**) | Anti-Rust reflex suppression + looped `k=4` stability on `distill_v2` |
| **`D_opencode_plan`** | Layer-disjoint MLP + Attn (`recurrent_bridge, r=4` on Dory; MLP+Attn on Nemotron) | Read-only multi-file exploration, localization, and structured planning (`Nemotron-SFT-OpenCode-v1` plan slice) |
| **`D_opencode_build`** | Layer-disjoint MLP + Attn (`recurrent_bridge, r=4` on Dory; MLP+Attn on Nemotron) | Surgical `edit` (`oldString`/`newString`) & tool-loop discipline (`Nemotron-SFT-OpenCode-v1` build slice) |
| **`O_blood`** *(secondary)* | Recurrent readout offset: **12.06M (46.00 MiB)** Nemotron | Targeted Mamba-2 uniform-decay ablation only (retired from Dory main track after Wave 1) |

---

## 3. Task Suites, Distillation Pack v2 & OpenCode Harnesses

### A. Core `blood-bench` Catalog (49 Tasks Across 3 Isolated Splits)

- **`train` (26 tasks: 20 core + 6 `ALGO_PSEUDOCODE`)**, **`eval` (15 tasks: 8 core `--preset core8` + 6 `ALGO_PSEUDOCODE` + `eval-shadow-div-guard`)**, and **`confirm` (8 untouched confirmation tasks `--preset confirm8`)** — all compiler-verified via `blood check`, `blood map --sig 'bench_task.*'`, `blood test`, strict `contract_violation_static` probes, and `0` 8-token overlap (`check-overlap`).
- **Paired Shadow Verification (`verify-shadow`):** `eval-shadow-div-guard`, `confirm-guard-slot-cap`, and `confirm-guard-temp-band` grade the exact same generated body under refined vs. unrefined scaffolds at zero extra inference cost (`both_pass`, `compiler_caught_bug`, `compiler_missed_bug`, `compiler_rejected_valid`, `runtime_trap_both`).
- **Three Separate Success Criteria (`@1` vs. `@final`):** `static_refinement_ok`, `dynamic_safety_ok`, `functional_correctness_ok`, and their intersection.

### B. Expanded Train-Only Distillation Pack (`blood_v0_0_28_distill_v2.jsonl`)

Built and audited strictly from `Split.TRAIN`, `vendor/blood/examples/`, and 140 freshly synthesized Blood `v0.0.28` programs (SHA-256 `792aca5a39e9441159b4d72517e2ebeac756ee5384f5d6ea46f7be79758ddbad`):
- **467 train-only records** (`0` 12-gram collisions with `eval` or `confirm`; `267` with `mask_prior_assistant_turns=True`): `167` `source_chunk`, `159` `opencode_source_edit`, `54` `compiler_repair`, `54` `opencode_compiler_repair`, `26` `train_task`, `7` `anti_rust_repair`.
- **100% compiler & harness verification:** `140/140` generated programs pass `blood check`/`test`/lint (**349 passing tests** across refinements, effects, data structures, algorithms, and multi-function modules); `54/54` broken drafts rejected across 19 diagnostic classes and `54/54` fixes passing; `213/213` OpenCode `edit` patches replayed cleanly through `OpenCodeWorkspace.dispatch` using live camelCase `oldString`/`newString`.
- **Fits Dory `max_seq_len=2048` with zero truncation:** Dory student lengths `p50=1,040`, `p90=1,475`, **`max=2,026`** (`0` over 2,048); target `p50=297`, `p90=680`, `max=1,168`. Teacher top-$k$ logits are precomputed once and reused across arms via `--teacher-cache` (~63 MB on disk).

### C. "Director's Cut" `SKILL.md` (Train-Only State-Capacity Ablation)

To test the information-theoretic capacity of Nemotron's **46.00 MiB** `S0` against Dory's **8.25 MiB** `S0`, we will synthesize a longer, comprehensive train-only `SKILL_DIRECTORS_CUT.md` (combining the official `SKILL.md`, a synthesized Blood `v0.0.28` reference manual, effect/refinement idioms, and worked non-eval examples—audited for `0` 12-gram overlap with `eval`/`confirm`). We then compare `s0_snapshot(standard)` vs. `s0_snapshot(directors_cut)` (both zero-gradient and `--init-s0` backprop-refined) using `scripts/inspect_s0.py`.

### D. OpenCode Build Harness (`--harness opencode`) & Plan-Mode Benchmark (`run-plan`)

- **Build Harness (`blood_bench/opencode.py`):** Exact OpenCode tool palette (`read`, `grep`, `glob`, `edit` with `oldString`/`newString`, `write`, `shell`, `skill`) with 2,000-line / 50 KiB truncation. Evaluated on both Blood (`eval`, `confirm`) and the 8-task Rust/Python non-Blood control suite (`control_tasks.py`).
- **Deterministic Plan-Mode Benchmark (`blood_bench/plan_tasks.py`, `run-plan` — Phase B):**
  - **12 multi-file tasks (`4–6` files each, zero hint comments, zero LLM-as-judge):** 6 Blood `v0.0.28` (`refinement-propagation`, `effect-wiring`, `fsm-verify`, `anti-rust-migration`, `recoverable-check`, `mut-ownership-slice`) + 6 Non-Blood Control (3 Rust: `error-propagation`, `trait-filter`, `concurrent-counter`; 3 Python: `cache-invalidation`, `rate-limit-burst`, `tx-rollback`).
  - **Read-only tool guardrails (`OPENCODE_PLAN_TOOLS`):** Exposes only `read`, `grep`, `glob` (plus optional `skill`); any attempted `edit`/`write`/`shell` is blocked and recorded as a `mutation_violation`.
  - **6-axis deterministic rubric on fenced ```` ```plan-json ````:** `no_mutations` (hard gate), `grounded_exploration`, `file_localization_f1` (penalizing distractors and protected tests), `symbol_recall`, `constraint_recall`, and `step_order_and_verify`.
  - **End-to-end `plan → build` handoff:** Feeds any planner's output (Luna, Frozen local, `D_opencode_plan`, `S0_blood + D_opencode_plan`) into a builder (`S0_blood + D_opencode_build`) to measure downstream `pass@1` lift and builder turns saved.

---

## 4. NVIDIA OpenCode Dataset & 2×2 Double-Dissociation Control

- **Source:** `nvidia/Nemotron-SFT-OpenCode-v1` (CC BY 4.0, zero Blood), partitioned via deterministic SHA-256 `uuid` holdout (`blood_bench/opencode_sft.py`) with defensive Blood contamination filtering.
- **Length alignment:** Export with `--max-chars 6800` for Dory (`max_seq_len=2048`) and `--max-chars 24000` for Nemotron on 96–128 GB; filter `opencode_plan` slices to `read`/`grep`/`glob`-aligned planning trajectories (`planning_and_task_structuring`, `architecture_and_design`).
- **2×2 Double-Dissociation Matrix (tested for both Build and Plan):**

| Config (Same Frozen Base) | Non-Blood OpenCode (Rust / Python) | `blood-bench` (Blood `v0.0.28`, `tiny_anchor`) | Isolated Claim |
|---|---|---|---|
| **1. Frozen Base** | Baseline $A_0$ | Baseline $B_0$ | Raw model on mainstream vs. novel language |
| **2. `+ D_opencode` only** (`plan` or `build`) | **Large gain** ($A_1 \gg A_0$) | **Modest gain** (better tool/plan discipline, still hits Blood syntax) | `D_opencode` transfers *harness/mode skill*, not Blood |
| **3. `+ S0_blood` only** | **Measured bleed** ($A_2 \le A_0$ while active; exact $A_0$ unplugged) | **Large gain** ($B_2 \gg B_0$) | `S0_blood` specifically carries Blood mastery |
| **4. `+ S0_blood + D_opencode`** (layer-disjoint) | **Measured bleed vs. $A_1$** (exact $A_1$ when `S0_blood` unplugged) | **Best score** ($B_3 > B_2$ and $B_3 > B_1$) | True **complementarity** with zero weight/state interference |

---

## 5. Verified Empirical Baselines & Wave 1 Results

### A. Hardened 24-Turn Mac OpenCode Baselines (Blood `v0.0.28`, Seed `421`)

| Model (Frozen) | Split | Skill Tool | Pass | Key Notes |
|---|---|---|---:|---|
| `gpt-6-luna` | `eval` (direct) | `full_skill` | 14/15 (93.3%) | Frontier reference |
| `gpt-6-luna` | `confirm` (`opencode`) | ON / OFF | **8/8** / **8/8** | 369,992 tok (ON) vs. 64,666 tok (OFF, `-82.5%`) |
| `gpt-6-luna` | `control` (Rust/Py) | — | **8/8** | Non-Blood OpenCode ceiling |
| `dory-k4` (MLX) | `confirm` (`opencode`) | ON / OFF | **5/8 (62.5%)** / **3/8 (37.5%)** | `+25 pp` skill lift; `13/13` & `17/17` edits |
| `dory-k4` (MLX) | `control` (Rust/Py) | — | **7/8 (87.5%)** | `22/22` edits; sole miss `ctrl-rs-glob-match` |

### B. Completed Wave 1 Sweep (Dory 2.0 4B on RTX 4090 16 GB, 40-Record Pack, 6 Epochs / 60 Steps, `eval` 15 Tasks)

| Arm | Trainable Params | FP32 MiB | Final Loss / KL | `tiny_anchor` `@1 → @all` | `no_anchor` `@1 → @all` | Decode `tok/s` | Key Finding |
|---|---:|---:|---|---:|---:|---:|---|
| Frozen (`full_skill`) | 0 | 0 | — | 2 → 4 | — | — | In-context 6,257-tok skill baseline |
| Frozen | 0 | 0 | — | 2 → 3 | 0 → 0 | 8.63 | Baseline |
| `s0_snapshot` (0 steps) | 0 | 8.25 | — | 2 → 3 | 0 → 0 | 8.59 | Raw forward state (`erank=5.03`, `cos=0.0005` vs. trained `S0`) |
| **`s0_blood`** | **2,162,688** | **8.25** | .0678 / .0357 | **2 → 5 (+2)** | **1 → 3 (+3)** | **8.65** | **Winner in both modes; beat `full_skill`, 0 decode tax, `erank=10.57/32`** |
| `o_blood` | 2,162,688 | 8.25 | .0697 / .0404 | 1 → 1 (-2) | 0 → 1 (+1) | 8.28 | Un-gated flat high-rank noise (`erank=17.55/32`) degraded eval |
| `s0_o_blood` | 4,325,376 | 16.50 | .0705 / .0409 | 1 → 3 (0) | 0 → 2 (+2) | 8.23 | `S0` partially rescued `O` but trailed `s0_blood` alone |
| `d_blood` (`all, r=8`) | 6,635,520 | 25.31 | **.0576 / .0267** | 1 → 2 (-1) | 0 → 0 (0) | 7.49 | Overfit 9,389 target tokens (707 params/tok) + 13% decode tax |
| `o_d_blood` | 8,798,208 | 33.56 | .0707 / .0410 | 0 → 1 (-2) | 0 → 1 (+1) | 7.28 | Worst score & throughput |

- **All 6 `ALGO_PSEUDOCODE` tasks remained `0/6`** across all Wave 1 arms (`s0_blood` went **5/9 = 55.6%** on core + shadow tasks).
- **Spectral takeaways (`scripts/inspect_s0.py`):** `s0_blood` uses only `erank = 10.57 / 32` (`k90 = 11.52`) on 40 records, leaving ~2/3 of per-head rank capacity open for `distill_v2`.

---

## 6. Phased Multi-Machine Roadmap (Phases A–D)

Compute is split cleanly across three machines so every variable is controlled without rushing:
- **Razer RTX 4090 Laptop (16 GB, free, 1–2+ days available):** All Dory 2.0 4B `distill_v2` proving and OpenCode Plan/Build swappable PEFT experiments.
- **RTX PRO 6000 Workstation (96 GB, 120-min promo credit, x86_64, expires `2027-01-31`):** Dedicated to **Nemotron 3 Nano 30B-A3B** Blood proving, Director's Cut `SKILL.md` state-capacity scaling, and targeted `O` Mamba-2 decay check.
- **DGX Spark (128 GB, 180-min promo credit, ARM64, expires `2027-01-31`):** Dedicated to **Nemotron 3 Nano** OpenCode SFT (`D_opencode_plan`, `D_opencode_build`), 2×2 double-dissociation, and `plan → build` hot-swap (plus any multi-seed confirmation overflow).

### Phase A — Dory 2.0 4B Proving on `distill_v2` (Razer 4090 16 GB)
1. Compute `v2_s0_snapshot.safetensors` and one shared `--teacher-cache` (~63 MB) over `runs/blood_v0_0_28_distill_v2.jsonl` (467 records, target-slice `logits_start`).
2. **Warm-start ablation (`S0` PrefixMemory-Tuning):** Compare **zero-init `s0_blood_v2`** vs. **`--init-s0 v2_s0_snapshot.safetensors` (`s0_blood_v2_warm`)** (2–3 epochs), inspecting `erank`, `k90`, and cosine drift with `scripts/inspect_s0.py`.
3. **Looped `recurrent_bridge` `D` & `S0 + D`:** Train `d_bridge_r4` (`1.80M`, `lora_lr=1e-4`, 2–3 epochs) and `s0+d_bridge_r4` (`3.96M`) / `s0+d_bridge_r8` (`5.76M`), evaluating `eval` (15 tasks, tracking `ALGO_PSEUDOCODE` lift) and `k=1` vs. `k=4` pass stability.

### Phase B — Dory OpenCode `plan` vs. `build` Swappable PEFTs (Razer 4090 16 GB)
1. Implement `blood_bench/plan_tasks.py` + `run-plan` (12 deterministic multi-file tasks: 6 Blood + 6 Rust/Python, zero hint comments) and baseline `gpt-6-luna` and Frozen Dory.
2. Export Dory-length-safe (`--max-chars 6800`) `opencode_plan` and `opencode_build` slices from `nvidia/Nemotron-SFT-OpenCode-v1`.
3. Train `d_opencode_plan` and `d_opencode_build` (`recurrent_bridge, r=4`, `1.80M`), run the **2×2 double-dissociation matrix**, and benchmark **`S0_blood + D_opencode_plan` $\to$ `S0_blood + D_opencode_build`** hot-swapping on one frozen Dory instance.

### Phase C — Nemotron 3 Nano 30B-A3B Blood Proving & Director's Cut `S0` (RTX PRO 6000 96 GB, 120m)
1. **0–25m:** Pull Nemotron 3 Nano 30B-A3B BF16, run Track 1 frozen baselines (Direct `eval`, OpenCode Build `confirm`/`control`, Plan).
2. **25–45m:** Snapshot `s0_snapshot(standard)` and `s0_snapshot(directors_cut)` (**12.06M / 46.00 MiB**), run `inspect_s0.py` to measure 46 MiB state utilization, and build shared `--teacher-cache` on `distill_v2`.
3. **45–110m:** Train and evaluate Nemotron `s0_blood` (zero-init vs. `--init-s0` from Director's Cut), `d_blood`, `s0+d_blood`, plus a targeted `o_blood` run to test the Mamba-2 uniform-decay prediction.
4. **110–120m:** Sync all adapters, `.summary.json`, `.jsonl`, and spectral reports; shut down cleanly.

### Phase D — Nemotron OpenCode `plan`/`build`, 2×2 Hot-Swap & 3-Seed Confirmation (DGX Spark 128 GB, 180m + Razer)
1. Train Nemotron `d_opencode_plan` and `d_opencode_build` (disjoint MLP + attention LoRA) on `Nemotron-SFT-OpenCode-v1`.
2. Run the full **2×2 double-dissociation** and **`S0_blood + D_opencode_plan` $\leftrightarrow$ `S0_blood + D_opencode_build`** hot-swap—testing whether adapted Dory and adapted Nemotron both beat out-of-the-box Nemotron on OpenCode.
3. Run **3-seed confirmation (`421`/`422`/`423`)** on the untouched **`confirm`** split (`--preset confirm8`, with paired shadow grading) for the winning Dory and Nemotron stacks, then publish `blood-bench` v0.2 and the technical report.

### Explicitly Deferred to Future Work
- **Low-rank `S0` compression / factorization** (compressing `S0` below 8.25 / 46.00 MiB based on `k90` effective rank).
- **Anchor-token optimization** (exploring alternative discrete anchor lengths, placements, or learned soft-token hybrids beyond `tiny_anchor`).
- **Cross-family generalization (`Qwen3.5-9B`/`27B`)** and real-repo `D_codebase` specialization (`pkg/bsqlite` / `pkg/verify`).
