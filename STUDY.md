# Blood-Bench study of initial recurrent state and layer-disjoint LoRA

**Status as of January 2, 2027 (Work in Progress).** Phase A dense BF16 experiments are underway: the `TEACHER_MANUAL` TRAIN probe, Phase A Step 1 (`SKILL.md` teacher, 7 checkpoints), and the Frozen BF16 `tiny_anchor` `eval` baseline are complete; Phase A Step 2 (`TEACHER_MANUAL` teacher) training and the Frozen BF16 `full_skill` `eval` baseline are actively running, with pinned-compiler `#43475fb3` `eval` of all Step 1 and Step 2 checkpoints next. Section 5 records current verified and in-progress Phase A data. The historical scores in Section 6 describe earlier development runs on retired graders and quantized checkpoints; **do not mix Section 6 baselines with current dense BF16 runs.** The existing `confirm8` tasks are development-observed, and the [proposed blind confirmation split](docs/confirm_v2.md) requires review and a separate freeze.

The MIT-licensed public benchmark targets Blood `v0.0.28` build `#43475fb3`. The study compares Dory 2.0 4B (`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`), Nemotron 3 Nano 30B-A3B (`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`), and the frontier reference `gpt-6-luna`. Model weights, third-party data, local logs, and checkpoints remain outside the public repository.

## 1. Research questions, vision, and exact claims

Blood has refinement types, typed effects, and an executable test harness. Its recent release motivates studying adaptation to a new language. Each checkpoint's pretraining and post-training exposure to Blood is unknown; release dates alone cannot establish absence of exposure.

### Research questions

1. Does backprop-training an initial recurrent state (`S0`) improve first-attempt correctness (`@1`) or success after compiler feedback (`@all`), and can it compress a long reference manual (`TEACHER_MANUAL`, 44.5K tokens) into an 8.25 MiB state? Compare zero initialization with a forward snapshot of a screened language guide.
2. Does a short syntax prompt (`tiny_anchor`, ~60 words) change the effect of `S0`? Estimate the interaction using all four combinations of prompt and state.
3. Does LoRA on nonrecurrent layers (`D`) complement `S0`? Test whether jointly trained `S0 + D_bridge_r4` outperforms parameter-matched `D_bridge_r8`, and whether the effect changes with Dory loop depth or transfers to Nemotron.
4. Does action supervision improve tool use across Rust, Python, and Blood? Compare language-only and mixed training separately, and distinguish joint co-training from zero-shot modular composition.
5. Does a planner improve a fixed builder's paired solve rate or reduce the cost of solving the same tasks?

### Vision and exact claims under test

The practical vision is **low-overhead, modular specialization for hybrid recurrent models**: keep a single frozen base model serving general reasoning, planning, and maintenance, and hot-swap tiny recurrent-state (`S0`) and layer-disjoint LoRA (`D`) adapters for specialized domains such as a new programming language without paying long-context prefill costs on every turn.

To keep conclusions sharp and falsifiable, the study tests five explicit claims and separates completed evidence from open hypotheses:

| Claim | Operational criterion | Current status |
|---|---|---|
| **C1. Learned context compression (`S0` + `tiny_anchor`)** | Trained `S0` + `tiny_anchor` beats frozen `tiny_anchor` and matches or beats frozen `full_skill` on held-out `eval` `@1`/`@all` while paying ~146 prefill tokens instead of 6.3K–44.5K. | **Open (WIP):** `TEACHER_MANUAL` probe shows −24.06% NLL on TRAIN; Step 2 `s0_zero` cut training CE by 16.2% vs. Step 1; held-out `eval` pending. |
| **C2. State-weight complementarity (`S0 + D` vs. `D_r8`)** | Layer-disjoint `s0_d_joint` (3.96M) beats parameter-matched `d_bridge_r8` (3.60M) on held-out `eval` `@1` and `@all`. Training-loss advantage alone is insufficient. | **Open (WIP):** Step 1 `s0_d_joint` beat `d_bridge_r8` on training KL and CE with lower `S0` norms at all 11 sites; held-out `eval` pending. |
| **C3. Near-zero decode overhead for `S0`** | Cached-decode TPOT with `S0` stays within ~0.1% of frozen (avoiding unmerged LoRA's ~4% overhead) while retaining hot-swap ergonomics. | **Supported on M1 Pro MLX:** ≤0.06% TPOT delta across 512–4,096 prompt tokens vs. +4.05–4.22% for unmerged LoRA; CUDA confirmation pending. |
| **C4. Modular OpenCode separation** | Frozen base handles Plan/general/non-Blood controls without regression while Blood `S0` (+ optional `D`) improves Blood Build when plugged in. | **Planned (Phase B):** Awaits expanded OpenCode SFT dataset and 2,048-token control baseline. |
| **C5. Cross-architecture transfer (Dory → Nemotron)** | Backprop `S0` and disjoint `D` transfer from Dory's Looped Gated DeltaProduct to Nemotron 3 Nano's Mamba-2 + MoE + Attention hybrid. | **Planned (Phase C):** Trainer/hook unit tests pass on miniature HF model; full 30B-A3B run scheduled on 96 GB GPU. |

**What this study does not claim:** Passing finite tests does not certify program correctness; training KL/CE reductions do not prove held-out accuracy; TRAIN-split teacher probes do not measure generalization; and single-seed `eval` screening (`seed=421`) is for development selection only, not confirmatory inference.

### Proposed adapters

| Component | Implementation | Comparison |
|---|---|---|
| `S0_blood` | Trainable initial state for each recurrent site, base weights frozen | Zero initialization, untrained snapshot, and snapshot refined by backpropagation |
| `tiny_anchor` | Short Blood syntax prompt (`TINY_ANCHOR_CORE`, ~60 words) | No anchor, tiny anchor, compressed guide, full language guide |
| `D_blood` | Layer-disjoint LoRA on nonrecurrent projections | Blood language supervision, with and without `S0` |
| `D_opencode_plan`, `D_opencode_build` | Separate LoRAs for read-only exploration and editing | Each mode on the same frozen base, with and without `S0` |
| `O_blood` | Additive recurrent readout offset | Secondary ablation on Nemotron |

Dory has 11 adapted Gated DeltaProduct sites of shape `(96, 32, 64)`, totaling **2,162,688 FP32 parameters (8.25 MiB)**. The repository's Nemotron configuration specifies 23 Mamba-2 sites of shape `(64, 64, 128)`, totaling **12,058,624 FP32 parameters (46.00 MiB)**—a configuration estimate pending full-model validation.

The Dory `recurrent_bridge` scope spans layers 12–38 around the 24-layer loop. It covers 40 projections with **1,802,240 trainable parameters at rank 4 (6.88 MiB)** or **3,604,480 at rank 8 (13.75 MiB)**. Disjoint placement keeps LoRA weights out of the recurrent mixers, though both components still interact through activations. On Nemotron 3 Nano (Hugging Face 5.x), `D` targets full Attention and shared MoE/MLP `nn.Linear` projections (excluding fused 3D routed-expert parameters), and training/supervision run with `enable_thinking=False` consistently. Stability across loop depths, generalization, and latency all require measurement.

## 2. Evaluation protocol

- **Precision.** Use only **dense BF16** checkpoints for all primary experiments. Defer quantization studies until primary hypotheses are resolved.
- **Frozen-model comparison.** Hold the supplied language guide and tasks fixed. Record actual request limits, supported decoding controls, and tool access. A common prompt does not equalize different tokenizers or backend policies.
- **Adapter comparison.** Hold the base checkpoint, harness, tool schema, decoding settings, and budget fixed within each comparison. Report paired task outcomes, including wins, losses, ties, and uncertainty. Vary training seeds separately from inference seeds; changing an inference seed at temperature zero does not establish independent replication.
- **Direct generation.** Report the first attempt (`@1`) and success within the specified repair budget (`@all`). A repair follows compiler feedback and is dependent on the previous attempt.
- **OpenCode turn budget.** Request 2,048 output tokens per model turn by passing `--max-tokens 2048` to `run --harness opencode`, `run-control`, and `run-plan`.
- **OpenCode Build.** Report the final graded workspace after the tool loop. Record changes to source files, tool turns, and exact edit applications separately. Successful replacement of a string says little about the correctness of the resulting program.
- **Cost.** Record prompt tokens, completion tokens, their sum, model wall time, grading time, and peak memory separately. Effective throughput is completion tokens divided by total model-request time, which includes prefill. A decode-only comparison requires repeated measurements at matched prompt and output lengths with cached generation timed separately.
- **Long-context training ergonomics (16 GB VRAM).** On 16 GB CUDA GPUs, dense BF16 45K-token teacher prefill fits with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Exact-parity optimizations—chunk-aligned multi-header teacher prefix grouping (avoiding 87.4% of `lang` and 87.9% of `mixed` teacher tokens at 0.0 FP32 logit difference) and host-side frozen prelude caching (`1.124 GiB` for 14 layers on `distill_v3_lang`)—reduce wall time without altering gradients.

### Pre-registered Dory comparisons

Use the language-only v3 pack and the same examples, order, update count, precision, and target-token budget for each matched arm. Use the 15-task `eval` split for development at four recurrent passes, greedy decoding, a 2,048-token output cap, and at most two visible-feedback repairs. The primary score is paired direct `@1` with `tiny_anchor`. Keep `@all` and first-attempt token costs separate. Use the same fixed training seed (`421`) for screening and record any later replication seeds separately. These comparisons guide selection; reserve confirmatory claims for the proposed locked comparison in [confirm_v2](docs/confirm_v2.md).

| Contrast | Fixed settings and decision |
|---|---|
| Approximate parameter match | Compare `D_bridge_r4` (1,802,240) with `S0_blood` (2,162,688), then `D_bridge_r8` (3,604,480) with jointly trained `S0_blood + D_bridge_r4` (3,964,928). Both LoRAs use `recurrent_bridge` and disjoint placement. Hold alpha/rank at 2. Report the 360,448-parameter gap in each pair. |
| Learning rate | Give each trained Dory arm three trials at 0.5×, 1×, and 2× its reference rates. Use `0.002` for state and `0.0002` for LoRA, setting both explicitly and scaling them together in joint arms. Report every score. Choose highest eval `@1`, then prefer the center rate, then the lower rate. Freeze that choice before blind testing. |
| Loss | For each of `S0_blood` and rank-4 bridge `D_blood`, compare pure KL (`--loss kl --top-k 64 --kl-temp 1 --ce-weight 0`) against hard-label `--loss ce`. KL is renormalized over the teacher's selected logits. The trainer's default KL includes an extra `0.1` CE term. Keep initialization, examples, and LR grid identical. |
| Placement | On Dory compare `placement="disjoint"` against `placement="all"` for the joint state and rank-4 bridge arm. Keep rank, scope, scaling, and schedule fixed. Adding GDP projections raises LoRA capacity from 1,802,240 parameters on 40 targets to 3,244,032 on 95. Report the counts and avoid attributing a difference solely to interference. |

**Zero-training prompt control.** Before scoring, condense the screened guide once to 800–1,000 Dory tokens, audit it for overlap, and record its hash. Supply it to the frozen model with `run --mode full_skill --skill-path <compressed-guide>`. Compare against no anchor, tiny anchor, full guide, and adapters on the same tasks. Plot mean actual first-request prefill tokens against `@1`. Mark a point dominated when another uses no more tokens and solves at least as many tasks, with one strict improvement. Report training cost separately.

**Retention.** Cross frozen and `S0_blood` with `no_anchor` and `tiny_anchor` at `run --distractor-tokens` 0, 2048, and 4096. Use the same adapter and the same synthetic archive at each length. The prefix follows the system instruction and precedes the task in the first user message. Both the state and any anchor therefore precede the distractor. Record the requested length, prefix digest, and actual prompt usage. Compare the paired state gain over frozen within each anchor at each length, then its change from length zero. Flag truncation or context overflow explicitly. Use direct `@1` first and analyze repairs and OpenCode separately, with guide access disabled for OpenCode.

**Latency and deployment.** Use [bench_latency.py](scripts/bench_latency.py) on dense Torch and MLX Dory checkpoints. For batch one and four passes, compare frozen, `S0`, unmerged LoRA, and the same LoRA merged into the weights. Match token IDs, precision, and device within backend. Use 512, 2,048, and 4,096 prompt tokens and 256 forced single-token cached steps. Interleave arms with a fixed seed, discard two warmups, and report medians and IQRs over seven trials per condition. Check merged/unmerged logit agreement at prefill and the final decode step. Report model-side TTFT through prefill logits including cache creation and state seeding, and TPOT in milliseconds per cached step. Exclude tokenization, sampling, network, loading, and merge time. These timings describe steady-state compute. For multi-tenant hot-swap serving compare `S0` with unmerged LoRA and measure adapter switch time and memory separately. For a dedicated deployment compare with merged LoRA and disclose merge time and storage per variant.

### Dory 2.0 4B pilot on Apple M1 Pro

These measurements used dense BF16 on MLX with four recurrent passes. The adapter measurements used Wave 1 checkpoints.

- **Cached decode.** At 512, 2,048, and 4,096 prompt tokens, median time per token with `S0_blood` stayed within 0.06% of frozen. Unmerged LoRA added 4.22%, 4.08%, and 4.05%, respectively. Merged LoRA added 4.17% at 512 and stayed within 0.06% of frozen at both longer lengths.
- **Retention.** From zero to 4,096 distractor tokens, mean `rel_state_l2` across the 11 final-loop GDP sites fell from 0.363 to 0.331 with `no_anchor` and from 0.397 to 0.359 with `tiny_anchor`. `S0_blood` retained **92.8%** and **79.3%** of its respective NLL gains over frozen (`p36` was the strongest survivor). [The probe](scripts/measure_s0_decay.py) scored one 80-token TRAIN reference (`train-prefix-sums`); it cannot isolate a KV-cache effect or establish held-out accuracy.
- **Frozen controls (1,024-token cap).** With caps of 24 turns and 1,024 output tokens per turn, frozen Dory passed **4/12** in `run-control` (4/6 Python, 0/6 Rust): 4/5 retained tasks, 0/3 replacements, and 0/4 harder tasks. Five of eight failures ended with `finish_reason=length`, motivating the 2,048-token budget. Rerun frozen at 2,048 tokens before comparing adapters.

## 3. Benchmarks and training data

### Core Blood tasks

The catalog contains 26 training candidates, 15 development tasks (`eval`), and eight previously observed tasks (`confirm`, selected by `--preset confirm8`). The 15 `eval` tasks include eight core tasks, six algorithm tasks, and a paired division task. Family screening can exclude catalog training candidates from the exported packs.

The grader checks public contracts from a separate consumer namespace, runs negative refinement probes after successful compilation, and runs behavioral tests when the interface permits. Report the outcomes for each criterion with its applicable denominator. Keep failures, unrun checks, inapplicable probes, and unmeasured interfaces distinct.

For `eval-shadow-div-guard`, `confirm-guard-slot-cap`, and `confirm-guard-temp-band`, the shadow comparison keeps the submitted program in scope and changes only the designated type annotation. Record unpaired submissions or unexercised helpers separately. Passing a finite test set demonstrates behavior on those cases; it cannot certify correctness on every input.

### Why the v2 pack was retired

The audited local file `blood_v0_0_28_distill_v2.jsonl` had SHA-256 `792aca5a39e9441159b4d72517e2ebeac756ee5384f5d6ea46f7be79758ddbad`. Its 467 rows comprised 167 source chunks, 159 source edits, 54 compiler repairs, 54 compiler-repair edits, 26 catalog tasks, and seven syntax repairs.

- The 140 generated programs passed 349 tests. All 54 broken drafts failed and their corrections passed. All 213 edit calls replayed. Compiling the serialized artifacts separately exposed **16 invalid standalone chunks and 11 invalid post-edit workspaces**.
- Despite zero literal 12-word collisions in the historical screen, **12 rows shared four evaluation algorithm families**. The KMP solution passed the evaluation after renaming its interface and exposing a helper. Other examples implemented Fenwick trees, disjoint sets, and Kahn sorting variants. Additional near neighbors included port ranges, stride counts, bounded windows, and temperature clamping.
- The 213 edit targets accounted for **32,784 of 156,190 supervised tokens**. Training a language adapter on this pack would also supervise OpenCode actions. With the full runtime tool schema rendered, 159 of these edits exceeded the Dory 2,048-token budget in the audit.

These observations concern v2. The five Wave 1 training logs identify the earlier 40-record pack.

### Replacement packs and extended teacher manual

The [v3 recipe](scripts/distill_v3.md) and [build lock](scripts/distill_v3.lock.json) define two hash-locked interventions over the same 173 source families:

- `runs/distill_v3_lang.jsonl` (SHA-256 `3267594b076c08212b20e73d07bc3e4d9702435860de45b56d8c0adf0c3546c7`): **222 records**, **104,520 target tokens** (143 `source_chunk`, 49 `compiler_repair`, 23 `train_task`, 7 `anti_rust_repair`; max student length 2,021 tokens; zero XML tool edits).
- `runs/distill_v3_mixed.jsonl` (SHA-256 `b78714cbfea1585ee1d159b029e1c6be2f90e584020f07d51fdd28484538d5f5`): **340 records**, **119,494 target tokens** (adds 92 `opencode_source_edit` + 26 `opencode_compiler_repair`, totaling 14,974 edit target tokens).

Match training budgets before attributing a difference to composition. Audit source families across training, evaluation, Plan, and Control; check literal and identifier-normalized overlap, including teacher messages, system prompts, guides, and added documents, and review near neighbors manually. The Plan tasks on Slot, Rate, and kiln transitions share material with `confirm8`, so avoid counting those suites as independent replication.

The deterministic extended teacher manual (`scripts/build_teacher_manual.py` → `runs/teacher_manual.md`) combines `SKILL.md` (minus Install), `language.md`, `traps.md`, `errors.md`, 105 `std.sig` signatures across 9 modules, and 13 official examples (`kqueue_server.blood` omitted): **44,506 Dory tokens** (44,540 rendered with chat/instruction markers), 143,465 bytes, SHA-256 `f46d14cb9855b22769cde9f6328562d3b5c4c0d2115f711178b9c621e2a4179d`, verified with **0 held-out overlaps**. Phase A compares `SKILL.md` (Step 1) against `TEACHER_MANUAL` (Step 2) under matched student prompts (`tiny_anchor`) and matched optimization budgets.

### Plan and Build

Build uses the OpenCode-style `read`, `grep`, `glob`, `edit`, `write`, `shell`, and optional `skill` tools. The 12 non-Blood Build controls cover six Rust and six Python workspaces. Four harder multi-module tasks cover immutable JSON patches, media negotiation, admissions, and text diffs. Three historical Rust fixtures share families with Blood (bounded window, run-length encoding, and Kahn sorting); keep those three for grader regression and training exclusion only, replacing their active slots with bowling, polygon containment, and sandpile stabilization. All seven additions use held-back tests. Report outcomes for the five retained controls, three replacements, and four harder tasks separately alongside the total. Re-measure frozen success to check for a ceiling before interpreting the interaction. Use isolated execution for untrusted model output; a temporary working directory alone does not isolate the host.

Plan has 12 tasks: six Blood, three Rust, and three Python. `verify-plan` checks an intended starter failure, a reference patch against visible and held-back tests, a failing no-op, and the reference plan. Blood's kiln fixture uses an exhaustive test over 12 state/command pairs (the pinned compiler rejects a top-level `verify` declaration).

The read-only planner may use `read`, `grep`, `glob`, and optionally the Blood guide. The grader requires structured per-file actions, agreement with the edit list, exclusion of protected files, dependency order, and a verification command. Grounding requires returned source spans; symbol and constraint recall remain lexical diagnostics. In the old rubric a source-copy control passed 9/12 with no proposed action—keep that control in regression tests.

Use `run-plan --builder-model` to compare a fixed builder given no plan, the source echo, the candidate plan, or the reference plan. Start every arm from identical files with matched builder budgets. Preserve the raw plan, final diff, paired outcome, builder turns, and token counts. Include candidate planning cost when estimating total cost.

## 4. OpenCode supervision and planned comparisons

The proposed external source is `nvidia/Nemotron-SFT-OpenCode-v1` at revision `556d5237acff203f3e1a0be49428634c3606cda2`. The historical audit sampled the first 12 MiB of each of four splits; those ordered prefixes cannot estimate corpus-wide prevalence. At the old 6,800-character limit neither slice yielded examples. At 24,000 characters, six of ten accepted Plan examples contained mutations, three Plan UUIDs also appeared in Build, and neither slice yielded a holdout at 0.5%. None of the 922 calls in 238 Build examples appeared in the final assistant target.

The revised exporter scans structured arguments and tool results, translates paths, and renders every supervised turn with the model tokenizer and tool schema. It selects one variant per normalized base question. A planning category reserves the group for Plan across a common source population, even if no eligible variant remains. Each assistant target receives its own loss with the preceding turns masked. Compare the same source revision, subsets, salt, and budgets across exports.

Plan SFT accepts a nonempty prose response after completed read-only calls. Use `--require-plan-json` to require the benchmark structure. The evaluation rubric stays fixed. Map `read_file` to `read`, `list` and `find_files` to `glob`, and `search` and `ripgrep` to `grep` only with compatible arguments. For named guide lookups, use Plan's existing read-only `skill` schema with a language-neutral description. Exclude `question`, mutations, and unsupported calls. These checks validate recorded actions and result pairing; they cannot verify the truth of a tool response or quality of a prose plan.

**Local replay of 621 complete rows** from the four ordered prefixes found 429 UUIDs and exactly disjoint normalized question sets (31 Plan, 193 Build, intersection 0). First-failure counts include 54 Plan candidates (26 question calls, 14 other unsupported tools, 10 mutations, three without actions) and 567 Build candidates (197 question calls, 156 other unsupported tools, 81 without actions, 19 without Build actions, one invalid argument list). That leaves one Plan and 113 Build rows before token filtering. None of the five aliases occurred in this sample.

| Dory context / holdout | Mode | Over budget | Eligible rows | Duplicate variants | Train / holdout groups | Train / holdout calls |
|---|---|---:|---:|---:|---:|---:|
| 2,048 / 0.5% | Plan | 1 | 0 | 0 | 0 / 0 | 0 / 0 |
| 2,048 / 0.5% | Build | 94 | 19 | 12 | 7 / 0 | 11 / 0 |
| 8,192 / 5% | Plan | 1 | 0 | 0 | 0 / 0 | 0 / 0 |
| 8,192 / 5% | Build | 14 | 99 | 53 | 45 / 1 | 248 / 4 |
| 16,384 / 25% | Plan | 0 | 1 | 0 | 1 / 0 | 5 / 0 |
| 16,384 / 25% | Build | 2 | 111 | 54 | 45 / 12 | 308 / 68 |

The sole Plan trajectory uses one file read and four guide loads before a prose architecture proposal. Its longest supervised turn takes 14,255 tokens. The table includes pre-publication counts. The exporter refused every empty holdout, including all three Plan runs. Reversing the input preserved the published Build hashes. The larger settings are sensitivity checks; expand the pinned sample and audit retained examples before training either arm.

Run the following matrix separately for Plan and Build. Measure outcomes on both Blood and the corresponding Rust/Python controls.

| Frozen base plus | Primary comparison |
|---|---|
| Neither adapter | Baseline for each suite |
| Mode-specific `D` | Transfer of tool behavior across languages |
| Language-only `S0` | Change in Blood correctness and possible spillover to controls |
| Both | Interaction on the predeclared outcome scale |

Repeat the comparison separately with mixed training to quantify the effect of prior edit supervision. Treat differences as hypotheses until measured; small suites, overlapping families, and near-ceiling controls limit interpretation.

## 5. Current Phase A results (Dense BF16, Work in Progress)

All measurements in this section use dense BF16 Dory 2.0 4B (`K=4`), locked v3 training data (`distill_v3_lang.jsonl`), `seed=421`, and pinned Blood `v0.0.28` build `#43475fb3` for evaluation.

### 5.1 Extended teacher context probe on TRAIN (complete)

To verify whether `TEACHER_MANUAL` supplies a materially stronger teacher distribution before training Step 2, all 26 eligible TRAIN tasks (4,604 reference tokens) were scored on Apple M1 Pro MLX in dense BF16 (`runs/teacher_probe/bf16_teacher_comparison.json`, 22m 46s total, 0.000000000 cache-restore parity).

| Prompt context | Prompt tokens | Prefill time | Peak memory | Token NLL | Top-1 accuracy |
|---|---:|---:|---:|---:|---:|
| `no_anchor` | 22 | 0.27 s | 9,201 MiB | 0.30119 | 92.22% |
| `tiny_anchor` | 146 | 1.05 s | 9,208 MiB | 0.24340 | 93.44% |
| `full_skill` (`SKILL.md`) | 6,257 | 36.86 s | 9,566 MiB | 0.20781 | 94.68% |
| `teacher_manual` | 44,540 | 386.41 s | 11,809 MiB | **0.15781** | **95.68%** |

- `tiny_anchor` closed 62% of the `no_anchor` → `full_skill` NLL gap at 146 tokens.
- `teacher_manual` cut token NLL by **24.06%** (−0.05000 vs. `full_skill`), raised top-1 accuracy by +1.00 pp, and improved **21/26 tasks** across **all 6/6 task families**: `collection_bounds` −0.13499 (5/5), `effects_and_errors` −0.09533 (3/3), `data_invariant` −0.06090 (3/5), `algo_pseudocode` −0.03705 (5/6), `scalar_refinement` −0.00425 (4/6), and `model_check` −0.00255 (1/1). Mean `KL(teacher_manual || full_skill)` was `0.056611`.
- **Scope note:** This is a TRAIN-split teacher-quality diagnostic; it validates teacher signal strength, not held-out `eval` accuracy.

### 5.2 Frozen dense BF16 `eval` baselines (in progress)

Direct generation on the 15-task `eval` split (`--harness direct --max-tokens 2048 --seed 421`, up to two compiler-feedback repairs, Apple M1 Pro MLX, pinned `#43475fb3`):

- **`tiny_anchor` (complete, 31m 47s):** **2/15 pass@1**, **3/15 pass@all** (`eval-effects-clock-ttl`, `eval-verify-airlock`, and `eval-shadow-div-guard` on first repair; 0/6 algorithms). All 12 unsolved tasks failed at `blood check`, and all 40 model completions ended cleanly with `finish_reason=stop`.
- **`full_skill` (in progress, 9/15 done):** **3/9** on non-algorithm tasks so far (`eval-safe-div-nonzero`, `eval-bounded-vec-dot`, `eval-verify-airlock`; missed `eval-effects-clock-ttl` and `eval-shadow-div-guard`). The six algorithm tasks remain in flight.

### 5.3 Phase A Step 1 training (`SKILL.md` teacher, complete — `eval` pending)

Trained on RTX 4090 Laptop 16 GB (WSL2, dense BF16, `distill_v3_lang.jsonl`, `tiny_anchor` student, KL + `0.1` CE, 6 epochs / 336 steps, `seed=421`, peak CUDA allocated `11.46–11.52 GiB`, 3h 29m 40s total across all 7 arms).

| Arm | Trainable params (FP32 MiB) | Last-epoch KL | Last-epoch CE | Wall time | Notes |
|---|---:|---:|---:|---:|---|
| `s0_snapshot` | 0 (8.25 MiB) | — | — | 14.96 s | Analytical forward snapshot of `SKILL.md` |
| `s0_zero` | 2,162,688 (8.25) | 0.01861 | 0.43571 | 2,533.13 s | Includes 809.14 s teacher cache; mean `S0` norm `7.7987` (`p17` `5.4991`, `p36` `11.2614`, `p38` `11.8755`) |
| `s0_warm` | 2,162,688 (8.25) | 0.01808 | 0.43459 | 1,930.61 s | Mean `S0` norm `9.5105`, mean `rel_delta_l2` `2.220`, mean `cos_vs_init` `0.488` (`p22` max cos `0.942`, `p38` max drift `4.300`) |
| `d_bridge_r4` | 1,802,240 (6.88) | 0.01773 | 0.43909 | 1,970.02 s | Disjoint `recurrent_bridge`, r=4, alpha=8 |
| `s0_d_joint` | 3,964,928 (15.13) | **0.01485** | **0.42532** | 2,055.18 s | Beat `d_bridge_r8` on both losses; lower `S0` norms at all 11 sites (mean `6.2470`, `p36` `8.9515`, `p38` `9.8559`) |
| `d_after_s0` | 1,802,240 (6.88) | 0.01186 | 0.40097 | 2,057.13 s | Trained 6 epochs on frozen `s0_zero` (6+6 total epochs, not budget-matched to 6-epoch arms) |
| `d_bridge_r8` | 3,604,480 (13.75) | 0.01584 | 0.43291 | 2,018.83 s | Parameter-matched LoRA control (r=8, alpha=16) |

Key structural observations (pending held-out `eval`): `s0_d_joint` outperformed parameter-matched `d_bridge_r8` on both KL and CE while shrinking `S0` norms at every site relative to `s0_zero`, consistent with a division of labor between initial recurrent state and bridge weights. `s0_warm` drifted far from the untrained snapshot and converged close to `s0_zero`.

### 5.4 Phase A Step 2 training (`TEACHER_MANUAL` teacher, in progress)

Matched RTX 4090 Laptop dense BF16 setup using `runs/teacher_manual.md` (44.5K tokens) as teacher with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, chunk-aligned teacher prefix caching, and host-side frozen prelude caching (`1,206,773,760` bytes = 1.124 GiB for 14 layers):

| Arm | Trainable params (FP32 MiB) | Last-epoch KL | Last-epoch CE | Wall time | Status |
|---|---:|---:|---:|---:|---|
| `s0_zero` | 2,162,688 (8.25) | **0.03900** | **0.36498** | — | Complete (14-layer prelude cache) |
| `d_bridge_r4` | 1,802,240 (6.88) | 0.04265 | 0.37534 | 27m 51s | Complete (12-layer prelude cache; ~15.2% faster than Step 1) |
| `s0_d_joint` | 3,964,928 (15.13) | *running* | *running* | — | In progress |
| `d_bridge_r8` | 3,604,480 (13.75) | *queued* | *queued* | — | Queued |

Early training signal (pending held-out `eval`): KL values are higher in absolute terms than Step 1 because the 44.5K teacher is sharper and farther from the frozen student, while **CE dropped sharply** (`s0_zero`: `0.43571 → 0.36498`, −16.2%, beating every Step 1 arm on CE). Notably, under `TEACHER_MANUAL`, `s0_zero` (2.16M) flipped ahead of `d_bridge_r4` (1.80M) on **both** KL (−8.6%) and CE (−0.0104), reversing the Step 1 KL order. Held-out `eval` on pinned `#43475fb3` will test whether this translates into higher `@1` / `@all` pass rates.

## 6. Historical results

**All results below predate the new validity checks and dense BF16 standardization.** The Mac OpenCode comparison records launch revision `3e513d8` (using quantized Dory MLX weights and earlier 8-task splits), before later changes to output truncation, hint removal, tests, and grading. The saved Dory Plan run (5/8) used the earlier eight-task suite. The previous grader recorded identical static-refinement and overall pass outcomes across 196 staged Blood attempts, including a behavioral failure that prevented independent negative probes. Keep these archived separately from Section 5.

### A. Saved Luna and Dory runs (`3e513d8`)

The task-level files in `runs/luna/`, `runs/luna_t24/`, and `runs/dory_mlx_t24/` support the following counts. OpenCode runs used a maximum of 24 model turns; the direct run allowed two repairs. These entries used seed 421.

| Model | Suite and harness | Context | First attempt | Final | Prompt tokens | Completion tokens | Total tokens |
|---|---|---|---:|---:|---:|---:|---:|
| Luna | eval, direct | `full_skill` | **12/15** | **15/15** | 113,966 | 20,189 | 134,155 |
| Luna | eval, OpenCode | `tiny_anchor`, skill on | — | **14/15** | 2,299,532 | 13,274 | 2,312,806 |
| Luna | confirm8, OpenCode | `no_anchor`, skill on | — | 8/8 | 369,992 | 3,004 | 372,996 |
| Luna | confirm8, OpenCode | `no_anchor`, skill off | — | 8/8 | 64,666 | 2,632 | 67,298 |
| Dory MLX, k=4 | confirm8, OpenCode | `no_anchor`, skill on | — | 5/8 | 559,768 | 7,595 | 567,363 |
| Dory MLX, k=4 | confirm8, OpenCode | `no_anchor`, skill off | — | 3/8 | 480,943 | 9,841 | 490,784 |
| Luna | control, OpenCode | Rust/Python | — | 8/8 | 69,921 | 5,301 | 75,222 |
| Dory MLX, k=4 | control, OpenCode | Rust/Python | — | 7/8 | 262,447 | 10,016 | 272,463 |

Luna loaded the guide on every OpenCode eval task; the one failed task accounted for 15 of its 20 successful edit applications. On confirm8, disabling the skill reduced Luna's prompt count by 82.5% while solving all eight tasks in both conditions.

Dory loaded the guide on three confirm8 tasks when available. Only Port and Temperature Band changed outcomes, both favoring availability (25 percentage points; exact two-sided sign test `p = 0.50` on two discordant pairs). Across the archive, nine runs contain 72 observations on the same eight tasks, useful for development and regression testing only.

### B. Wave 1 Dory 2.0 4B

The five training sidecars in `runs/wave1_adapters/adapters/` identify the earlier 40-record pack (SHA-256 `f7fc252c19440c5228764d9d81a78e2e3e39a6543741f765283eae8a60dd6861`), 9,389 target tokens per epoch, six epochs, and 60 steps on an RTX 4090 Laptop GPU. The archive lacks matching per-task Wave 1 evaluation logs; the table preserves the previously reported scores and rates for provenance. Only the training statistics and checkpoint analyses could be checked directly.

| Arm | Trainable parameters | Last epoch loss / KL | Tiny anchor @1 → @all | No anchor @1 → @all | Reported tokens/s |
|---|---:|---:|---:|---:|---:|
| Frozen | 0 | — | 2 → 3 | 0 → 0 | 8.63 |
| Forward snapshot | 0 | — | 2 → 3 | 0 → 0 | 8.59 |
| `s0_blood` | 2,162,688 | 0.06780 / 0.03566 | 2 → 5 | 1 → 3 | 8.65 |
| `o_blood` | 2,162,688 | 0.06969 / 0.04039 | 1 → 1 | 0 → 1 | 8.28 |
| `s0_o_blood` | 4,325,376 | 0.07048 / 0.04091 | 1 → 3 | 0 → 2 | 8.23 |
| `d_blood` (all eligible layers, rank 8) | 6,635,520 | 0.05760 / 0.02665 | 1 → 2 | 0 → 0 | 7.49 |
| `o_d_blood` | 8,798,208 | 0.07074 / 0.04097 | 0 → 1 | 0 → 1 | 7.28 |

Counts are out of 15. The separate frozen full-guide condition was reported at **2/15 first and 4/15 after repairs**. Frozen tiny anchor and trained `S0` with tiny anchor also started at 2/15; the difference emerged after repair, and no Wave 1 arm solved any of the six algorithm tasks.

On the final-count scale, the combined `S0` and anchor interaction is **5 − 3 − 3 + 0 = −1 task**, giving no evidence of a positive additive interaction. A one-task margin over the full guide does not establish superiority, LoRA's lower training loss alone does not diagnose overfitting, and the historical rates cannot resolve decode overhead.

[State inspection](scripts/inspect_s0.py) gives a mean effective rank of 10.57 and mean `k90` of 11.52 for trained `S0` (snapshot: 5.03 and 5.36; offset: 17.55 and 17.26). With NumPy's default FP32 tolerance, 1,054 of 1,056 trained heads had numerical rank 32. Neither statistic measures spare capacity; test compression by evaluating compressed checkpoints.

[Historical regression tests](tests/test_history.py) reconcile these local records when present; missing artifacts are reported as skips.

## 7. Proposed roadmap

1. **Phase A, Dory language experiments (in progress).** Finish the Frozen BF16 `full_skill` `eval` baseline and Step 2 (`TEACHER_MANUAL`) training, then evaluate all Step 1 and Step 2 checkpoints on pinned `#43475fb3` `eval` (`direct`, `tiny_anchor`, `--max-tokens 2048`). Add the compressed-guide control, complete the pre-registered LR/loss/placement/zero-vs-warm contrasts in Section 2, and test selected checkpoints at loop depths 1 and 4, across the retention grid, and in the CUDA latency benchmark. Rerun hardened 12-task `run-control` at `--max-tokens 2048` for Frozen and top winning adapters.
2. **Phase B, Dory OpenCode.** Distinguish **joint co-training** (`S0_blood + D_blood`, both updated together on Blood) from a **zero-shot modular plug-in** (`S0_blood + D_opencode`, independently trained components combined at inference without joint updates or combination-specific tuning). Require nonempty, adequately sized train and held-out action sets for each OpenCode mode first. Run the four cells in Section 4 separately for Plan and Build, including the fixed-builder comparison, keeping language-only and mixed interventions separate.
3. **Phase C, Nemotron 3 Nano.** Add shared teacher-prefix caching to `nemotron_train.py` before spending GPU window time. Check state-sensitive logits, checkpointed gradients, updates, and save/load parity on the target backend before interpreting any score, then run the minimum decisive matrix below.
4. **Phase D, Nemotron OpenCode and prospective confirmation.** Repeat the paired design. Freeze task families, hidden tests, primary outcome, model selection rule, budgets, and training seeds before opening the new blind set (`confirm_v2`), keeping it strictly separate from development.

### Minimum decisive Nano matrix for a 120-minute 96 GB GPU window

Pre-stage checkpoints and screened data. Count loading, backend validation, training, evaluation, and artifact saving against the window. Use one fixed language-only subset, matched training updates for trained arms, and the same eval tasks, `tiny_anchor`, decoding, and first-attempt budget throughout. Estimate remaining capacity from the first timed steps before committing to a common update count. Run these five cells in order:

| Priority | Arm | Question |
|---:|---|---|
| 1 | Frozen | What does the unchanged checkpoint solve? |
| 2 | `s0_snapshot` | What changes with a screened guide snapshot alone? |
| 3 | `s0_blood` | What does training from that same snapshot add? |
| 4 | `d_blood` | What does disjoint LoRA alone add? |
| 5 | `s0+d_blood` | What does joint training add over each component, using the same state start as cell 3? |

Reserve time to save metrics and adapters before the cutoff. If the minimum matrix is incomplete, report missing cells and withhold conclusions that require them. Only after all five cells finish, use remaining time for **stretch runs** of `O_blood` and the expanded-guide snapshot, keeping them exploratory. Quantization, state compression, and cross-family composition remain future work.
