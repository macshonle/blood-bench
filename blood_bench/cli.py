"""Command-line entry point for blood-bench (invoked via `uv run blood-bench`)."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

from .catalog import check_records_eval_overlap, check_train_eval_overlap, get_tasks, heldout_family_ids
from .control_tasks import evaluate_control_task, get_control_tasks, verify_control_task
from .opencode import chat_complete_tools, evaluate_task_opencode
from .plan_tasks import evaluate_plan_task, get_plan_tasks, verify_plan_task
from .runner import (
    PINNED_BLOOD_VERSION,
    chat_complete_rich,
    check_pinned_blood_version,
    distractor_prefix,
    evaluate_task,
    export_distill_pack,
    grade_shadow_pair,
    grade_solution,
    preflight,
    verify_anti_rust_repairs,
)
from .schema import ContextMode, HarnessMode, Split, TaskFamily, TaskRun
from .telemetry import RunTelemetryTracker


def _default_skill_path() -> Path:
    return Path("vendor/blood/SKILL.md")


def _finish_reason_counts(runs: list[TaskRun]) -> dict[str, int]:
    return dict(Counter(a.finish_reason or "unknown" for r in runs for a in r.attempts))


def _add_training_inputs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--teacher-cache", type=Path,
        help="Optional .pt path to save/reuse precomputed teacher top-k logits across arms",
    )
    parser.add_argument(
        "--teacher-manual", type=Path, metavar="PATH",
        help="Replace the guide in each KL teacher's system message. Use a separate cache for each manual.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--init-s0", type=Path, metavar="PATH", help="Warm-start trainable S0 from a checkpoint")
    group.add_argument(
        "--frozen-s0", type=Path, metavar="PATH",
        help="Condition the student on fixed S0 while training d, o or o+d. Saves only the trained arm.",
    )


def _run_identity(tasks: list) -> dict:
    """Identify the fixtures and actual harness source even in a dirty checkout."""
    code = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        code.update(path.name.encode())
        code.update(hashlib.sha256(path.read_bytes()).digest())
    fixtures = json.dumps([dataclasses.asdict(t) for t in tasks], sort_keys=True, ensure_ascii=False)
    return {
        "harness_sha256": code.hexdigest(),
        "fixtures_sha256": hashlib.sha256(fixtures.encode()).hexdigest(),
        "family_ids": {t.id: t.family_id for t in tasks},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="blood-bench")
    sub = parser.add_subparsers(dest="command", required=True)

    p_pre = sub.add_parser("preflight", help="Check that the pinned Blood CLI is available")
    p_pre.add_argument("--blood-cmd", default="blood", help="e.g. 'blood' or 'wsl blood'")
    p_pre.add_argument(
        "--allow-version-mismatch",
        action="store_true",
        help=f"Allow a Blood compiler version other than pinned {PINNED_BLOOD_VERSION}",
    )

    p_list = sub.add_parser("list", help="List benchmark tasks")
    p_list.add_argument("--split", choices=[s.value for s in Split], default=None)
    p_list.add_argument("--family", choices=[f.value for f in TaskFamily], default=None)

    p_ov = sub.add_parser("check-overlap", help="Verify zero n-token overlap between train and eval/confirm")
    p_ov.add_argument("--ngram", type=int, default=8)
    p_ov.add_argument("--pack", type=Path, action="append", default=[],
                      help="Scan every serialized text field and family ID in a training JSONL")

    p_ref = sub.add_parser(
        "verify-refs",
        help="Compile and test every task's reference solution (including interface & negative checks)",
    )
    p_ref.add_argument("--blood-cmd", default="blood", help="e.g. 'blood' or 'wsl blood'")
    p_ref.add_argument("--split", choices=[s.value for s in Split], default=None)
    p_ref.add_argument("--family", choices=[f.value for f in TaskFamily], default=None)

    p_vrep = sub.add_parser(
        "verify-repairs",
        help="Verify every anti-Rust repair pair fails blood check before fix and passes after fix",
    )
    p_vrep.add_argument("--blood-cmd", default="blood", help="e.g. 'blood' or 'wsl blood'")

    p_vshad = sub.add_parser(
        "verify-shadow",
        help="Verify paired refined vs. unrefined shadow grading across all 5 canonical verification outcomes",
    )
    p_vshad.add_argument("--blood-cmd", default="blood", help="e.g. 'blood' or 'wsl blood'")

    p_run = sub.add_parser(
        "run",
        help="Evaluate an OpenAI-compatible model endpoint (pass@1 + repair@k) against Blood",
    )
    p_run.add_argument("--base-url", required=True, help="OpenAI-compatible /v1 base URL (local server or hosted API)")
    p_run.add_argument("--model", required=True, help="Model ID exposed by the endpoint")
    p_run.add_argument(
        "--mode",
        choices=[m.value for m in ContextMode],
        default=ContextMode.TINY_ANCHOR.value,
    )
    p_run.add_argument(
        "--harness",
        choices=[h.value for h in HarnessMode],
        default=HarnessMode.DIRECT.value,
        help="Evaluation harness: 'direct' (pass@1 + repair) or 'opencode' (multi-turn tool loop)",
    )
    p_run.add_argument("--split", choices=[s.value for s in Split], default=Split.EVAL.value)
    p_run.add_argument("--family", choices=[f.value for f in TaskFamily], default=None)
    p_run.add_argument(
        "--preset",
        choices=["core8", "confirm8"],
        default=None,
        help="Convenience task subset: 'core8' (8 non-algo eval tasks) or 'confirm8' (8 confirm tasks)",
    )
    p_run.add_argument("--skill-path", type=Path, default=_default_skill_path())
    p_run.add_argument("--max-repairs", type=int, default=2)
    p_run.add_argument("--distractor-tokens", type=int, default=0, metavar="N",
                       help="Prepend a synthetic repository archive to the task (approximate Dory tokens)")
    p_run.add_argument("--max-turns", type=int, default=24, help="Max tool turns for --harness opencode (default 24)")
    p_run.add_argument(
        "--no-skill-tool",
        action="store_true",
        help="Disable the on-demand `skill` tool in --harness opencode (pure skill-off arm)",
    )
    p_run.add_argument("--temperature", type=float, default=0.0)
    p_run.add_argument("--max-tokens", type=int, default=2048)
    p_run.add_argument("--seed", type=int, default=421)
    p_run.add_argument("--timeout-s", type=float, default=120.0)
    p_run.add_argument("--blood-cmd", default="blood", help="e.g. 'blood' or 'wsl blood'")
    p_run.add_argument(
        "--allow-version-mismatch",
        action="store_true",
        help=f"Allow running against a Blood compiler version other than pinned {PINNED_BLOOD_VERSION}",
    )
    p_run.add_argument("--api-key-env", default="", help="Env var holding API key (e.g. OPENAI_API_KEY)")
    p_run.add_argument("--out", type=Path, default=None, help="Output JSONL path (companion .summary.json also written)")

    p_dist = sub.add_parser(
        "export-distill",
        help="Export zero-leakage teacher/student distillation JSONL (SKILL.md + train split only)",
    )
    p_dist.add_argument("--skill-path", type=Path, default=_default_skill_path())
    p_dist.add_argument(
        "--extra-doc",
        type=Path,
        action="append",
        default=[],
        help="Optional extra reference doc (e.g. vendor/blood/references/language.md)",
    )
    p_dist.add_argument(
        "--examples-dir",
        type=Path,
        default=None,
        help="Optional directory of bundled .blood examples (e.g. vendor/blood/examples)",
    )
    p_dist.add_argument(
        "--max-example-chars",
        type=int,
        default=2500,
        help="Skip bundled examples larger than this many characters (default 2500; 0 disables cap)",
    )
    p_dist.add_argument(
        "--source-dir",
        type=Path,
        action="append",
        default=[],
        help="Recursive directory of real .blood sources (e.g. Blood stdlib, Ryu, examples) to chunk and ingest",
    )
    p_dist.add_argument(
        "--max-chunk-chars",
        type=int,
        default=3200,
        help="Max character budget per top-level chunk from --source-dir (default 3200; 0 disables chunking)",
    )
    p_dist.add_argument(
        "--repair-log",
        type=Path,
        action="append",
        default=[],
        help="Train-split run JSONL log to convert failed attempts into masked multi-turn repair records",
    )
    p_dist.add_argument("--no-repairs", action="store_true", help="Omit anti-Rust repair pairs")
    p_dist.add_argument(
        "--no-opencode-style",
        action="store_true",
        help="Disable OpenCode read/edit tool-call framing for --source-dir and --repair-log records",
    )
    p_dist.add_argument("--blood-cmd", default="blood")
    p_dist.add_argument("--out", type=Path, default=Path("runs/distill_custom.jsonl"))

    p_vctrl = sub.add_parser(
        "verify-control",
        help="Verify the 12-task non-Blood Rust/Python OpenCode control suite (starter and no-op fail, ref passes)",
    )
    p_vctrl.add_argument("--lang", choices=["python", "rust"], default=None)

    p_rctrl = sub.add_parser(
        "run-control",
        help="Evaluate an endpoint on the 12-task non-Blood Rust/Python OpenCode control suite",
    )
    p_rctrl.add_argument("--base-url", required=True)
    p_rctrl.add_argument("--model", required=True)
    p_rctrl.add_argument("--lang", choices=["python", "rust"], default=None)
    p_rctrl.add_argument("--max-turns", type=int, default=24)
    p_rctrl.add_argument("--temperature", type=float, default=0.0)
    p_rctrl.add_argument("--max-tokens", type=int, default=2048)
    p_rctrl.add_argument("--seed", type=int, default=421)
    p_rctrl.add_argument("--timeout-s", type=float, default=120.0)
    p_rctrl.add_argument("--api-key-env", default="")
    p_rctrl.add_argument("--out", type=Path, default=None)

    p_vplan = sub.add_parser(
        "verify-plan",
        help="Verify the 12-task multi-file OpenCode Plan-mode suite (6 Blood + 6 Rust/Python)",
    )
    p_vplan.add_argument("--blood-cmd", default="blood")
    p_vplan.add_argument("--domain", choices=["blood", "control"], default=None)
    p_vplan.add_argument("--lang", choices=["blood", "rust", "python"], default=None)

    p_rplan = sub.add_parser(
        "run-plan",
        help="Evaluate an endpoint on the 12-task deterministic read-only OpenCode Plan-mode benchmark",
    )
    p_rplan.add_argument("--base-url", required=True)
    p_rplan.add_argument("--model", required=True)
    p_rplan.add_argument("--domain", choices=["blood", "control"], default=None)
    p_rplan.add_argument("--lang", choices=["blood", "rust", "python"], default=None)
    p_rplan.add_argument(
        "--mode",
        choices=[m.value for m in ContextMode],
        default=ContextMode.TINY_ANCHOR.value,
    )
    p_rplan.add_argument("--skill-path", type=Path, default=_default_skill_path())
    p_rplan.add_argument("--no-skill-tool", action="store_true")
    p_rplan.add_argument("--max-turns", type=int, default=12)
    p_rplan.add_argument("--temperature", type=float, default=0.0)
    p_rplan.add_argument("--max-tokens", type=int, default=2048)
    p_rplan.add_argument("--seed", type=int, default=421)
    p_rplan.add_argument("--timeout-s", type=float, default=120.0)
    p_rplan.add_argument("--api-key-env", default="")
    p_rplan.add_argument("--out", type=Path, default=None)
    p_rplan.add_argument("--builder-model", help="Also compare all four plan arms on this fixed builder")
    p_rplan.add_argument("--builder-base-url", help="Defaults to the planner endpoint")
    p_rplan.add_argument("--builder-max-turns", type=int, default=24)
    p_rplan.add_argument("--blood-cmd", default="blood")

    p_srv = sub.add_parser(
        "serve",
        help="Serve Dory 2.0 4B over an OpenAI-compatible API with native XML tool calling (MLX or CUDA)",
    )
    p_srv.add_argument(
        "--model-dir",
        required=True,
        help="Local dense BF16 model path (e.g. ../dory2/bf16) or HF repo ID (nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16)",
    )
    p_srv.add_argument("--backend", choices=["auto", "mlx", "torch"], default="auto")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8081)
    p_srv.add_argument("--s0-path", type=Path, default=None, help="Optional default S0 .safetensors adapter")
    p_srv.add_argument("--s-offset-path", type=Path, default=None, help="Optional default O (s_offset) .safetensors adapter")
    p_srv.add_argument("--lora-path", type=Path, default=None, help="Optional default LoRA .safetensors adapter")
    p_srv.add_argument(
        "--adapters",
        action="append",
        default=[],
        metavar="NAME=[s0:|s_offset:|lora:|bundle:]PATH",
        help="Hot-swappable named adapters (supports '+' composite specs) exposed as dory-k4:NAME",
    )

    p_tr = sub.add_parser(
        "train-dory",
        help="Train or snapshot a Dory 2.0 adapter (s0_snapshot, s0, o, s0+o, d, s0+d, o+d, s0+o+d)",
    )
    p_tr.add_argument("--model-dir", required=True, help="Local Dory 2.0 checkpoint folder or HF repo ID")
    p_tr.add_argument(
        "--arm",
        required=True,
        choices=["s0_snapshot", "s0", "o", "s0+o", "d", "s0+d", "o+d", "s0+o+d"],
        help="Wave 1 adapter arm to capture or train",
    )
    p_tr.add_argument("--out", type=Path, required=True, help="Output .safetensors path (also writes .meta.json)")
    p_tr.add_argument("--distill-path", type=Path, default=Path("runs/distill_v3_lang.jsonl"))
    p_tr.add_argument("--skill-path", type=Path, default=_default_skill_path())
    _add_training_inputs(p_tr)
    p_tr.add_argument("--loss", choices=["kl", "ce"], default="kl", help="Top-k raw-logit KL or hard-label CE")
    p_tr.add_argument("--student-mode", choices=["tiny_anchor", "no_anchor"], default="tiny_anchor")
    p_tr.add_argument("--passes", type=int, default=4, choices=[1, 2, 3, 4])
    p_tr.add_argument("--epochs", type=int, default=6)
    p_tr.add_argument("--lr", type=float, default=2e-3)
    p_tr.add_argument("--lora-lr", type=float, default=None)
    p_tr.add_argument("--weight-decay", type=float, default=0.0)
    p_tr.add_argument("--grad-accum", type=int, default=4)
    p_tr.add_argument("--max-grad-norm", type=float, default=1.0)
    p_tr.add_argument("--warmup-ratio", type=float, default=0.1)
    p_tr.add_argument("--top-k", type=int, default=64)
    p_tr.add_argument("--kl-temp", type=float, default=1.0)
    p_tr.add_argument("--ce-weight", type=float, default=0.1)
    p_tr.add_argument("--max-seq-len", type=int, default=2048)
    p_tr.add_argument("--seed", type=int, default=421)
    p_tr.add_argument("--lora-rank", type=int, default=8)
    p_tr.add_argument("--lora-alpha", type=float, default=16.0)
    p_tr.add_argument("--lora-placement", choices=["disjoint", "all"], default="disjoint")
    p_tr.add_argument("--lora-scope", choices=["all", "recurrent", "recurrent_bridge"], default="all")
    p_tr.add_argument("--snapshot-loop", choices=["last", "mean", "first"], default="last")
    p_tr.add_argument("--no-grad-checkpoint", action="store_true")
    p_tr.add_argument("--max-records", type=int, default=0)
    p_tr.add_argument("--device", default=None)

    p_osft = sub.add_parser(
        "export-opencode-sft",
        help="Stream nvidia/Nemotron-SFT-OpenCode-v1 into disjoint train/holdout JSONL slices",
    )
    p_osft.add_argument("--slice", required=True, choices=["opencode_build", "opencode_plan"])
    p_osft.add_argument("--dataset-id", default="nvidia/Nemotron-SFT-OpenCode-v1")
    p_osft.add_argument("--subset", action="append", default=[], help="HF subset(s); defaults to standard 4 subsets")
    p_osft.add_argument("--local-jsonl", type=Path, action="append", default=[], help="Offline/cached JSONL input(s)")
    p_osft.add_argument("--train-out", type=Path, required=True)
    p_osft.add_argument("--holdout-out", type=Path, required=True)
    p_osft.add_argument("--max-train", type=int, default=2000)
    p_osft.add_argument("--max-holdout", type=int, default=500)
    p_osft.add_argument("--holdout-fraction", type=float, default=0.005)
    p_osft.add_argument("--max-seq-len", type=int, default=2048)
    p_osft.add_argument("--require-plan-json", action="store_true",
                        help="Require a structured benchmark plan in opencode_plan (default accepts prose)")
    p_osft.add_argument("--tokenizer", type=Path, default=Path("../dory2/model/tokenizer.json"),
                        help="Dory tokenizer JSON or local HF tokenizer directory")
    p_osft.add_argument("--revision", help="Override the pinned upstream dataset revision")
    p_osft.add_argument("--salt", default="blood-bench-opencode-v2")

    p_ntr = sub.add_parser(
        "train-nemotron",
        help="Train or snapshot a Nemotron 3 Nano Mamba-2/LoRA adapter (s0_snapshot, s0, o, s0+o, d, s0+d, o+d, s0+o+d)",
    )
    p_ntr.add_argument(
        "--model-dir",
        default="nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
        help="Local Nemotron-H checkpoint folder or HF repo ID",
    )
    p_ntr.add_argument(
        "--arm",
        required=True,
        choices=["s0_snapshot", "s0", "o", "s0+o", "d", "s0+d", "o+d", "s0+o+d"],
    )
    p_ntr.add_argument("--out", type=Path, required=True)
    p_ntr.add_argument("--distill-path", type=Path, default=Path("runs/distill_v3_lang.jsonl"))
    p_ntr.add_argument("--skill-path", type=Path, default=_default_skill_path())
    _add_training_inputs(p_ntr)
    p_ntr.add_argument("--loss", choices=["kl", "ce"], default="kl")
    p_ntr.add_argument("--student-mode", choices=["tiny_anchor", "no_anchor"], default="tiny_anchor")
    p_ntr.add_argument("--epochs", type=int, default=4)
    p_ntr.add_argument("--lr", type=float, default=2e-3)
    p_ntr.add_argument("--lora-lr", type=float, default=None)
    p_ntr.add_argument("--weight-decay", type=float, default=0.0)
    p_ntr.add_argument("--grad-accum", type=int, default=4)
    p_ntr.add_argument("--max-grad-norm", type=float, default=1.0)
    p_ntr.add_argument("--warmup-ratio", type=float, default=0.1)
    p_ntr.add_argument("--top-k", type=int, default=64)
    p_ntr.add_argument("--kl-temp", type=float, default=1.0)
    p_ntr.add_argument("--ce-weight", type=float, default=0.1)
    p_ntr.add_argument("--max-seq-len", type=int, default=2048)
    p_ntr.add_argument("--seed", type=int, default=421)
    p_ntr.add_argument("--lora-rank", type=int, default=8)
    p_ntr.add_argument("--lora-alpha", type=float, default=16.0)
    p_ntr.add_argument("--lora-placement", choices=["disjoint", "all"], default="disjoint")
    p_ntr.add_argument("--no-grad-checkpoint", action="store_true")
    p_ntr.add_argument("--max-records", type=int, default=0)
    p_ntr.add_argument("--device", default=None)

    args = parser.parse_args(argv)

    if args.command in ("train-dory", "train-nemotron"):
        from .training_checks import validate_s0_options, validate_teacher_manual

        try:
            validate_s0_options(args.arm, args.init_s0, args.frozen_s0, args.out)
            validate_teacher_manual(args.arm, args.loss, args.teacher_manual)
        except ValueError as exc:
            parser.error(str(exc))

    if args.command == "preflight":
        out = preflight(args.blood_cmd)
        if not out.ok:
            print(f"FAILED (rc={out.returncode}): {out.stderr.strip() or out.stdout.strip()}", file=sys.stderr)
            return 1
        ver_str = out.stdout.strip() or out.stderr.strip()
        if not args.allow_version_mismatch and not check_pinned_blood_version(out):
            print(
                f"VERSION MISMATCH: expected Blood {PINNED_BLOOD_VERSION}, got '{ver_str}'. "
                f"Pass --allow-version-mismatch to override.",
                file=sys.stderr,
            )
            return 1
        print(f"OK ({out.wall_ms} ms): {ver_str}")
        return 0

    if args.command == "list":
        split = Split(args.split) if args.split else None
        family = TaskFamily(args.family) if args.family else None
        for task in get_tasks(split=split, family=family):
            print(f"{task.split.value:7s}  {task.family.value:18s}  {task.id:28s}  {task.title}")
        return 0

    if args.command == "check-overlap":
        from .catalog import check_control_overlap
        from .runner import _distill_text

        collisions = check_train_eval_overlap(args.ngram)
        control_hits = check_control_overlap(args.ngram)
        heldout = heldout_family_ids()
        packs = args.pack or [p for p in (Path("runs/distill_v3_lang.jsonl"), Path("runs/distill_v3_mixed.jsonl")) if p.is_file()]
        for pack in packs:
            rows = [json.loads(line) for line in pack.read_text(encoding="utf-8").splitlines() if line.strip()]
            if not rows:
                parser.error(f"Empty pack {pack}")
            for row in rows:
                if row.get("split") != "train" or not row.get("family_id") or row["family_id"] in heldout:
                    parser.error(f"Invalid split or held-out family in {pack}: {row.get('id')}")
            collisions.extend(check_records_eval_overlap(
                [(r["id"], _distill_text(r)) for r in rows], max(12, args.ngram)))
            print(f"Checked {len(rows)} records in {pack}")
        if collisions or control_hits:
            for control, task, span in control_hits:
                print(f"OVERLAP control={control} other={task}: {span}", file=sys.stderr)
            for tr, ev, span in collisions:
                print(f"OVERLAP train={tr} heldout={ev}: {span}", file=sys.stderr)
            return 1
        excluded = [t.id for t in get_tasks(Split.TRAIN) if t.family_id in heldout]
        print(f"Quarantined catalog families: {', '.join(excluded)}")
        print("OK: active Control tasks share no family, literal or normalized hits with Blood or Plan.")
        print(f"OK: no literal or normalized hits in eligible training data against eval, confirm, Plan or Control "
              f"({args.ngram} words for prompts, {max(12, args.ngram)} for artifacts).")
        return 0

    if args.command in ("verify-refs", "verify-repairs", "verify-shadow"):
        if not check_pinned_blood_version(preflight(args.blood_cmd)):
            print("Verification requires Blood 0.0.28 build #43475fb3", file=sys.stderr)
            return 1

    if args.command == "verify-refs":
        split = Split(args.split) if args.split else None
        family = TaskFamily(args.family) if args.family else None
        tasks = get_tasks(split=split, family=family)
        passed = 0
        for task in tasks:
            if not task.reference_solution.strip():
                print(f"SKIP  {task.id:28s}  (no reference solution)")
                continue
            res = grade_solution(task, task.reference_solution, blood_cmd=args.blood_cmd)
            if res.passed:
                passed += 1
                print(f"PASS  {task.id:28s}  ({res.wall_ms} ms)")
            else:
                print(
                    f"FAIL  {task.id:28s}  stage={res.failure_stage} check={res.check_ok} "
                    f"iface={res.interface_ok} test={res.test_ok} "
                    f"neg={res.negative_rejects_ok} ({res.wall_ms} ms)\n{res.diagnostic}",
                    file=sys.stderr,
                )
        print(f"\nVerified {passed}/{len(tasks)} reference solutions.")
        return 0 if passed == len(tasks) else 1

    if args.command == "verify-repairs":
        rows = verify_anti_rust_repairs(blood_cmd=args.blood_cmd)
        passed = 0
        for rid, broken_failed, fixed_passed, diag in rows:
            if broken_failed and fixed_passed:
                passed += 1
                print(f"PASS  {rid}")
            else:
                print(f"FAIL  {rid}  {diag}", file=sys.stderr)
        print(f"\nVerified {passed}/{len(rows)} anti-Rust repair pairs.")
        return 0 if passed == len(rows) else 1

    if args.command == "verify-shadow":
        cases = [
            ("confirm-guard-slot-cap", "if x <= 31 { x } else { 31 }", "both_pass"),
            ("confirm-guard-slot-cap", "if x <= 32 { x } else { 31 }", "compiler_caught_bug"),
            ("confirm-guard-slot-cap", "if x < 31 { x } else { 30 }", "compiler_missed_bug"),
            ("confirm-guard-slot-cap", "std.num.min(x, 31)", "refined_rejected_unrefined_tests_passed"),
            ("confirm-guard-slot-cap", "Slot(x)", "runtime_trap_both"),
            (
                "confirm-guard-temp-band",
                "if t < -20 { -20 } else if t > 40 { 40 } else { t }",
                "both_pass",
            ),
            (
                "confirm-guard-temp-band",
                "if t < -20 { -20 } else if t > 41 { 40 } else { t }",
                "compiler_caught_bug",
            ),
            (
                "eval-shadow-div-guard",
                "if d >= 1 { .Some(divide(n, d)) } else { .None }",
                "both_pass",
            ),
            (
                "eval-shadow-div-guard",
                "if d >= 0 { .Some(divide(n, d)) } else { .None }",
                "compiler_caught_bug",
            ),
        ]
        tasks_by_id = {t.id: t for t in get_tasks()}
        passed = 0
        for tid, body, expected in cases:
            task = tasks_by_id[tid]
            res = grade_shadow_pair(task, body, blood_cmd=args.blood_cmd)
            ok = res.regime == expected
            if ok:
                passed += 1
                print(f"PASS  {tid:24s}  regime={res.regime:23s}  body={body}")
            else:
                print(
                    f"FAIL  {tid:24s}  expected={expected} got={res.regime}  body={body}",
                    file=sys.stderr,
                )
        print(f"\nVerified {passed}/{len(cases)} paired shadow-grading cases.")
        return 0 if passed == len(cases) else 1

    if args.command == "export-distill":
        if not args.skill_path.exists():
            print(f"Missing skill file: {args.skill_path}", file=sys.stderr)
            return 1
        count = export_distill_pack(
            args.out,
            skill_path=args.skill_path,
            extra_docs=tuple(args.extra_doc),
            examples_dir=args.examples_dir,
            max_example_chars=args.max_example_chars,
            source_dirs=tuple(args.source_dir),
            max_chunk_chars=args.max_chunk_chars,
            repair_logs=tuple(args.repair_log),
            include_repairs=not args.no_repairs,
            blood_cmd=args.blood_cmd,
            include_opencode_style=not args.no_opencode_style,
        )
        digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
        print(f"Exported {count} train-only distillation records to {args.out} (sha256={digest})")
        return 0

    if args.command == "run":
        if args.distractor_tokens < 0:
            parser.error("--distractor-tokens must be nonnegative")
        prefix = distractor_prefix(args.distractor_tokens)
        mode = ContextMode(args.mode)
        harness = HarnessMode(args.harness)
        skill_text: str | None = None
        if mode is ContextMode.FULL_SKILL:
            if not args.skill_path.exists():
                print(f"FULL_SKILL mode requires {args.skill_path}", file=sys.stderr)
                return 1
            skill_text = args.skill_path.read_text(encoding="utf-8")
        elif harness is HarnessMode.OPENCODE and args.skill_path.exists():
            # Stage SKILL.md into .opencode/skills/blood/SKILL.md for optional on-demand `skill` tool calls.
            skill_text = args.skill_path.read_text(encoding="utf-8")

        api_key = ""
        if args.api_key_env:
            api_key = os.environ.get(args.api_key_env, "").strip()
            if not api_key:
                print(
                    f"Environment variable {args.api_key_env} is not set or empty. "
                    f"Export it (e.g. `export {args.api_key_env}=...`) and retry.",
                    file=sys.stderr,
                )
                return 1
        if args.preset == "core8":
            tasks = [
                t
                for t in get_tasks(split=Split.EVAL)
                if t.family not in (TaskFamily.ALGO_PSEUDOCODE, TaskFamily.REFINEMENT_SHADOW)
            ]
        elif args.preset == "confirm8":
            tasks = get_tasks(split=Split.CONFIRM)
        else:
            split = Split(args.split) if args.split else None
            family = TaskFamily(args.family) if args.family else None
            tasks = get_tasks(split=split, family=family)

        def complete(messages: list[dict[str, str]]):
            return chat_complete_rich(
                base_url=args.base_url,
                model=args.model,
                messages=messages,
                api_key=api_key,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                seed=args.seed,
                timeout_s=args.timeout_s,
            )

        def complete_tools(messages: list[dict[str, object]], tools: list[dict[str, object]]):
            return chat_complete_tools(
                base_url=args.base_url,
                model=args.model,
                messages=messages,
                tools=tools,
                api_key=api_key,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                seed=args.seed,
                timeout_s=args.timeout_s,
            )

        runs = []
        pass_at_1 = 0
        pass_total = 0
        blood_ver = preflight(args.blood_cmd)
        if not blood_ver.ok:
            print(
                f"Blood compiler preflight failed (rc={blood_ver.returncode}): "
                f"{blood_ver.stderr.strip() or blood_ver.stdout.strip()}",
                file=sys.stderr,
            )
            return 1
        blood_version = (blood_ver.stdout or blood_ver.stderr).strip()
        if not args.allow_version_mismatch and not check_pinned_blood_version(blood_ver):
            print(
                f"Blood version mismatch: expected {PINNED_BLOOD_VERSION}, got '{blood_version}'. "
                f"Pass --allow-version-mismatch to override.",
                file=sys.stderr,
            )
            return 1
        enable_skill_tool = not args.no_skill_tool
        tracker = RunTelemetryTracker.start(base_url=args.base_url)

        for task in tasks:
            if harness is HarnessMode.OPENCODE:
                tr = evaluate_task_opencode(
                    task,
                    mode=mode,
                    model=args.model,
                    turn_fn=complete_tools,
                    skill_text=skill_text,
                    distractor_tokens=args.distractor_tokens,
                    enable_skill_tool=enable_skill_tool,
                    max_turns=args.max_turns,
                    blood_cmd=args.blood_cmd,
                )
            else:
                tr = evaluate_task(
                    task,
                    mode=mode,
                    model=args.model,
                    complete_fn=complete,
                    skill_text=skill_text,
                    distractor_tokens=args.distractor_tokens,
                    max_repairs=args.max_repairs,
                    blood_cmd=args.blood_cmd,
                )
            runs.append(tr)
            if tr.passed:
                pass_total += 1
                if harness is HarnessMode.OPENCODE:
                    tag = f"PASS@{tr.tool_turns}t"
                elif len(tr.attempts) == 1:
                    pass_at_1 += 1
                    tag = "PASS@1"
                else:
                    tag = f"PASS@R{len(tr.attempts) - 1}"
            else:
                tag = "FAIL  "
            model_ms = sum(a.wall_ms for a in tr.attempts)
            check_ms = sum(a.grade.wall_ms for a in tr.attempts)
            if harness is HarnessMode.OPENCODE:
                edit_str = f"{tr.edit_successes}/{tr.edit_calls}"
                print(
                    f"{tag:7s}  {task.id:24s}  turns={tr.tool_turns}  edits={edit_str:5s}  "
                    f"skill={int(tr.skill_loaded)}  model={model_ms}ms  blood={check_ms}ms"
                )
            else:
                print(f"{tag}  {task.id:24s}  attempts={len(tr.attempts)}  model={model_ms}ms  blood={check_ms}ms")

        telemetry = tracker.finish(base_url=args.base_url)
        total_prompt_tokens = sum(a.prompt_tokens for r in runs for a in r.attempts)
        total_completion_tokens = sum(a.completion_tokens for r in runs for a in r.attempts)
        total_model_wall_ms = sum(a.wall_ms for r in runs for a in r.attempts)
        total_grade_wall_ms = sum(a.grade.wall_ms for r in runs for a in r.attempts)
        first_grades = [r.attempts[0].grade for r in runs if r.attempts]
        final_grades = [r.attempts[-1].grade for r in runs if r.attempts]
        failure_stages: dict[str, int] = {}
        for g in final_grades:
            if not g.passed:
                stage = g.failure_stage or "unknown"
                failure_stages[stage] = failure_stages.get(stage, 0) + 1

        def _criteria_counts(grades: list) -> dict[str, object]:
            return {
                "outcomes": {
                    name: {status: sum(g.criteria[name] == status for g in grades)
                           for status in ("pass", "fail", "unrun", "inapplicable", "unmeasured")}
                    for name in grades[0].criteria
                } if grades else {},
                "static_refinement_ok": sum(1 for g in grades if g.static_refinement_ok),
                "dynamic_safety_ok": sum(1 for g in grades if g.dynamic_safety_ok),
                "functional_correctness_ok": sum(1 for g in grades if g.functional_correctness_ok),
                "all_three_ok": sum(
                    1
                    for g in grades
                    if g.static_refinement_ok and g.dynamic_safety_ok and g.functional_correctness_ok
                ),
            }

        def _shadow_counts(atts: list) -> dict[str, int]:
            counts: dict[str, int] = {}
            for a in atts:
                if a.shadow is not None:
                    reg = a.shadow.regime
                    counts[reg] = counts.get(reg, 0) + 1
            return counts

        per_task: list[dict[str, object]] = []
        for r in runs:
            p_tok = sum(a.prompt_tokens for a in r.attempts)
            c_tok = sum(a.completion_tokens for a in r.attempts)
            m_ms = sum(a.wall_ms for a in r.attempts)
            g_ms = sum(a.grade.wall_ms for a in r.attempts)
            last_a = r.attempts[-1] if r.attempts else None
            row: dict[str, object] = {
                "task_id": r.task_id,
                "passed": r.passed,
                "attempts": len(r.attempts),
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "model_wall_ms": m_ms,
                "grade_wall_ms": g_ms,
                "tokens_per_sec": round(c_tok / (m_ms / 1000.0), 2) if m_ms > 0 else None,
                "finish_reasons": [a.finish_reason for a in r.attempts if a.finish_reason],
                "failure_stage": None if r.passed else (last_a.grade.failure_stage if last_a else "unknown"),
                "shadow_regime": (last_a.shadow.regime if (last_a and last_a.shadow) else None),
            }
            if harness is HarnessMode.OPENCODE:
                row["tool_turns"] = r.tool_turns
                row["edit_calls"] = r.edit_calls
                row["edit_successes"] = r.edit_successes
                row["skill_loaded"] = r.skill_loaded
            per_task.append(row)

        first_atts = [r.attempts[0] for r in runs if r.attempts]
        final_atts = [r.attempts[-1] for r in runs if r.attempts]
        first_attempt = next((a for r in runs for a in r.attempts), None)
        summary: dict[str, object] = {
            **_run_identity(tasks),
            "model": args.model,
            "mode": mode.value,
            "harness": harness.value,
            "distractor_tokens": args.distractor_tokens,
            "distractor_sha256": hashlib.sha256(prefix.encode()).hexdigest() if prefix else None,
            "split": tasks[0].split.value if tasks else args.split,
            "family": None if args.preset else args.family,
            "preset": args.preset,
            "temperature": args.temperature,
            "effective_temperature": first_attempt.effective_temperature if first_attempt else None,
            "max_tokens": args.max_tokens,
            "effective_max_tokens": first_attempt.effective_max_tokens if first_attempt else None,
            "seed": args.seed,
            "blood_version": blood_version,
            "skill_sha256": (
                hashlib.sha256(skill_text.encode("utf-8")).hexdigest() if skill_text else None
            ),
            "total": len(tasks),
            "pass_total": pass_total,
            "check_ok_count": sum(1 for g in final_grades if g.check_ok),
            "interface_ok_count": sum(1 for g in final_grades if g.interface_ok),
            "test_ok_count": sum(1 for g in final_grades if g.test_ok),
            "negative_rejects_ok_count": sum(1 for g in final_grades if g.negative_rejects_ok),
            "criteria_at_1": _criteria_counts(first_grades) if harness is HarnessMode.DIRECT else None,
            "criteria_final": _criteria_counts(final_grades),
            "shadow_regimes_at_1": _shadow_counts(first_atts) if harness is HarnessMode.DIRECT else None,
            "shadow_regimes_final": _shadow_counts(final_atts),
            "failure_stages": failure_stages,
            "finish_reasons": _finish_reason_counts(runs),
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "total_tokens": total_prompt_tokens + total_completion_tokens,
            "total_model_wall_ms": total_model_wall_ms,
            "total_grade_wall_ms": total_grade_wall_ms,
            "effective_tokens_per_sec": (
                round(total_completion_tokens / (total_model_wall_ms / 1000.0), 2)
                if total_model_wall_ms > 0
                else None
            ),
            "telemetry": telemetry,
            "per_task": per_task,
        }
        if harness is HarnessMode.OPENCODE:
            total_edits = sum(r.edit_calls for r in runs)
            ok_edits = sum(r.edit_successes for r in runs)
            summary["max_turns"] = args.max_turns
            summary["skill_tool_enabled"] = enable_skill_tool
            summary["edit_calls"] = total_edits
            summary["edit_successes"] = ok_edits
            summary["edit_success_rate"] = (ok_edits / total_edits) if total_edits > 0 else None
            summary["avg_tool_turns"] = (sum(r.tool_turns for r in runs) / len(runs)) if runs else 0.0
            summary["skill_load_count"] = sum(1 for r in runs if r.skill_loaded)
            esr = f"{ok_edits}/{total_edits}" if total_edits > 0 else "n/a"
            print(
                f"\nSummary ({args.model}, {mode.value}, opencode): pass={pass_total}/{len(tasks)}, "
                f"edits={esr}, avg_turns={summary['avg_tool_turns']:.1f}, "
                f"skill_loads={summary['skill_load_count']}/{len(tasks)}"
            )
        else:
            summary["max_repairs"] = args.max_repairs
            summary["pass_at_1"] = pass_at_1
            solved_within = {
                str(k): sum(1 for r in runs if r.passed and len(r.attempts) <= k + 1)
                for k in range(args.max_repairs + 1)
            }
            summary["solved_within_k_repairs"] = solved_within
            print(
                f"\nSummary ({args.model}, {mode.value}): pass@1={pass_at_1}/{len(tasks)}, "
                f"pass@all={pass_total}/{len(tasks)}, repairs={solved_within}"
            )

        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("w", encoding="utf-8") as f:
                for tr in runs:
                    f.write(json.dumps(dataclasses.asdict(tr), ensure_ascii=False) + "\n")
            summary_path = args.out.with_suffix(".summary.json")
            summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            print(f"Wrote {args.out} and {summary_path}")
        return 0

    if args.command == "verify-control":
        tasks = get_control_tasks(args.lang)
        passed = 0
        for task in tasks:
            starter_failed, ref_passed, diag = verify_control_task(task)
            if starter_failed and ref_passed:
                passed += 1
                print(f"PASS  {task.id:24s}  ({task.language})  starter and no-op failed, reference passed")
            else:
                print(
                    f"FAIL  {task.id:24s}  starter_and_noop_failed={starter_failed} ref_passed={ref_passed}\n{diag}",
                    file=sys.stderr,
                )
        print(f"\nVerified {passed}/{len(tasks)} control tasks.")
        return 0 if passed == len(tasks) else 1

    if args.command == "run-control":
        api_key = ""
        if args.api_key_env:
            api_key = os.environ.get(args.api_key_env, "").strip()
            if not api_key:
                print(
                    f"Environment variable {args.api_key_env} is not set or empty.",
                    file=sys.stderr,
                )
                return 1
        tasks = get_control_tasks(args.lang)

        def complete_ctrl_tools(messages: list[dict[str, object]], tools: list[dict[str, object]]):
            return chat_complete_tools(
                base_url=args.base_url,
                model=args.model,
                messages=messages,
                tools=tools,
                api_key=api_key,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                seed=args.seed,
                timeout_s=args.timeout_s,
            )

        tracker = RunTelemetryTracker.start(base_url=args.base_url)
        runs = []
        pass_total = 0
        for task in tasks:
            tr = evaluate_control_task(
                task,
                model=args.model,
                turn_fn=complete_ctrl_tools,
                max_turns=args.max_turns,
            )
            runs.append(tr)
            if tr.passed:
                pass_total += 1
                tag = f"PASS@{tr.tool_turns}t"
            else:
                tag = "FAIL  "
            model_ms = sum(a.wall_ms for a in tr.attempts)
            check_ms = sum(a.grade.wall_ms for a in tr.attempts)
            edit_str = f"{tr.edit_successes}/{tr.edit_calls}"
            print(
                f"{tag:7s}  {task.id:24s}  lang={task.language:6s}  turns={tr.tool_turns}  "
                f"edits={edit_str:5s}  model={model_ms}ms  test={check_ms}ms"
            )

        telemetry = tracker.finish(base_url=args.base_url)
        total_edits = sum(r.edit_calls for r in runs)
        ok_edits = sum(r.edit_successes for r in runs)
        total_prompt_tokens = sum(a.prompt_tokens for r in runs for a in r.attempts)
        total_completion_tokens = sum(a.completion_tokens for r in runs for a in r.attempts)
        total_model_wall_ms = sum(a.wall_ms for r in runs for a in r.attempts)
        total_grade_wall_ms = sum(a.grade.wall_ms for r in runs for a in r.attempts)
        per_task_ctrl: list[dict[str, object]] = [
            {
                "task_id": r.task_id,
                "passed": r.passed,
                "tool_turns": r.tool_turns,
                "edit_calls": r.edit_calls,
                "edit_successes": r.edit_successes,
                "finish_reasons": [a.finish_reason for a in r.attempts if a.finish_reason],
                "prompt_tokens": sum(a.prompt_tokens for a in r.attempts),
                "completion_tokens": sum(a.completion_tokens for a in r.attempts),
                "model_wall_ms": sum(a.wall_ms for a in r.attempts),
                "grade_wall_ms": sum(a.grade.wall_ms for a in r.attempts),
            }
            for r in runs
        ]
        summary: dict[str, object] = {
            **_run_identity(tasks),
            "model": args.model,
            "suite": "control",
            "effective_max_tokens": runs[0].attempts[0].effective_max_tokens if runs else None,
            "effective_temperature": runs[0].attempts[0].effective_temperature if runs else None,
            "language": args.lang or "all",
            "harness": HarnessMode.OPENCODE.value,
            "max_turns": args.max_turns,
            "seed": args.seed,
            "total": len(tasks),
            "pass_total": pass_total,
            "edit_calls": total_edits,
            "edit_successes": ok_edits,
            "edit_success_rate": (ok_edits / total_edits) if total_edits > 0 else None,
            "finish_reasons": _finish_reason_counts(runs),
            "avg_tool_turns": (sum(r.tool_turns for r in runs) / len(runs)) if runs else 0.0,
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "total_tokens": total_prompt_tokens + total_completion_tokens,
            "total_model_wall_ms": total_model_wall_ms,
            "total_grade_wall_ms": total_grade_wall_ms,
            "effective_tokens_per_sec": (
                round(total_completion_tokens / (total_model_wall_ms / 1000.0), 2)
                if total_model_wall_ms > 0
                else None
            ),
            "telemetry": telemetry,
            "per_task": per_task_ctrl,
        }
        esr = f"{ok_edits}/{total_edits}" if total_edits > 0 else "n/a"
        print(
            f"\nSummary ({args.model}, control/{summary['language']}, opencode): "
            f"pass={pass_total}/{len(tasks)}, edits={esr}, avg_turns={summary['avg_tool_turns']:.1f}"
        )
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("w", encoding="utf-8") as f:
                for tr in runs:
                    f.write(json.dumps(dataclasses.asdict(tr), ensure_ascii=False) + "\n")
            summary_path = args.out.with_suffix(".summary.json")
            summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            print(f"Wrote {args.out} and {summary_path}")
        return 0

    if args.command == "verify-plan":
        tasks = get_plan_tasks(domain=args.domain, language=args.lang)
        passed = 0
        for task in tasks:
            ok, score, diag = verify_plan_task(task, blood_cmd=args.blood_cmd)
            if ok:
                passed += 1
                print(f"PASS  {task.id:32s}  domain={task.domain:7s}  lang={task.language:6s}  score={score:.3f}")
            else:
                print(
                    f"FAIL  {task.id:32s}  score={score:.3f}\n{diag}",
                    file=sys.stderr,
                )
        print(f"\nVerified {passed}/{len(tasks)} Plan-mode tasks.")
        return 0 if passed == len(tasks) else 1

    if args.command == "run-plan":
        if args.builder_model and not args.out:
            parser.error("--builder-model requires --out to retain paired outcomes")
        if args.max_turns < 1 or args.builder_max_turns < 1:
            parser.error("turn limits must be positive")
        mode = ContextMode(args.mode)
        skill_text: str | None = None
        if mode is ContextMode.FULL_SKILL:
            if not args.skill_path.exists():
                print(f"FULL_SKILL mode requires {args.skill_path}", file=sys.stderr)
                return 1
            skill_text = args.skill_path.read_text(encoding="utf-8")
        elif not args.no_skill_tool and args.skill_path.exists():
            skill_text = args.skill_path.read_text(encoding="utf-8")

        api_key = ""
        if args.api_key_env:
            api_key = os.environ.get(args.api_key_env, "").strip()
            if not api_key:
                print(
                    f"Environment variable {args.api_key_env} is not set or empty.",
                    file=sys.stderr,
                )
                return 1

        tasks = get_plan_tasks(domain=args.domain, language=args.lang)
        enable_skill_tool = not args.no_skill_tool

        paired = []
        if args.builder_model and any(t.domain == "blood" for t in tasks):
            if not check_pinned_blood_version(preflight(args.blood_cmd)):
                parser.error("paired builds require the pinned Blood compiler")

        def complete_builder(messages, tools):
            return chat_complete_tools(
                base_url=args.builder_base_url or args.base_url, model=args.builder_model,
                messages=messages, tools=tools, api_key=api_key if not args.builder_base_url else "",
                temperature=args.temperature, max_tokens=args.max_tokens, seed=args.seed, timeout_s=args.timeout_s,
            )

        def complete_plan_tools(messages: list[dict[str, object]], tools: list[dict[str, object]]):
            return chat_complete_tools(
                base_url=args.base_url,
                model=args.model,
                messages=messages,
                tools=tools,
                api_key=api_key,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                seed=args.seed,
                timeout_s=args.timeout_s,
            )

        tracker = RunTelemetryTracker.start(base_url=args.base_url)
        runs = []
        pass_total = 0
        for task in tasks:
            tr = evaluate_plan_task(
                task,
                mode=mode,
                model=args.model,
                turn_fn=complete_plan_tools,
                skill_text=skill_text,
                enable_skill_tool=enable_skill_tool,
                max_turns=args.max_turns,
            )
            runs.append(tr)
            if args.builder_model:
                from .handoff import paired_builds

                paired.append(paired_builds(
                    task, tr, builder=args.builder_model, turn_fn=complete_builder,
                    max_turns=args.builder_max_turns, seed=args.seed, blood_cmd=args.blood_cmd,
                ))
            if tr.passed:
                pass_total += 1
                tag = f"PASS@{tr.tool_turns}t"
            else:
                tag = "FAIL  "
            print(
                f"{tag:7s}  {task.id:32s}  score={tr.plan_score:.3f}  "
                f"f1={tr.grade.file_localization_f1:.2f}  mut={tr.grade.mutation_violations}  "
                f"turns={tr.tool_turns}  model={tr.wall_ms}ms"
            )

        telemetry = tracker.finish(base_url=args.base_url)
        mean_score = (sum(r.plan_score for r in runs) / len(runs)) if runs else 0.0
        mean_f1 = (sum(r.grade.file_localization_f1 for r in runs) / len(runs)) if runs else 0.0
        total_mutations = sum(r.grade.mutation_violations for r in runs)
        total_prompt_tokens = sum(r.prompt_tokens for r in runs)
        total_completion_tokens = sum(r.completion_tokens for r in runs)
        total_model_wall_ms = sum(r.wall_ms for r in runs)
        summary: dict[str, object] = {
            **_run_identity(tasks),
            "model": args.model,
            "suite": "plan",
            "skill_sha256": hashlib.sha256(skill_text.encode()).hexdigest() if skill_text else None,
            "effective_max_tokens": runs[0].effective_max_tokens if runs else None,
            "effective_temperature": runs[0].effective_temperature if runs else None,
            "domain": args.domain or "all",
            "language": args.lang or "all",
            "mode": mode.value,
            "skill_tool_enabled": enable_skill_tool,
            "max_turns": args.max_turns,
            "seed": args.seed,
            "total": len(tasks),
            "pass_total": pass_total,
            "mean_plan_score": round(mean_score, 4),
            "mean_file_f1": round(mean_f1, 4),
            "total_mutation_violations": total_mutations,
            "avg_tool_turns": round((sum(r.tool_turns for r in runs) / len(runs)) if runs else 0.0, 2),
            "skill_load_count": sum(1 for r in runs if r.skill_loaded),
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "total_tokens": total_prompt_tokens + total_completion_tokens,
            "total_model_wall_ms": total_model_wall_ms,
            "effective_tokens_per_sec": (
                round(total_completion_tokens / (total_model_wall_ms / 1000.0), 2)
                if total_model_wall_ms > 0
                else None
            ),
            "telemetry": telemetry,
            "per_task": [
                {
                    "task_id": r.task_id,
                    "domain": r.domain,
                    "language": r.language,
                    "passed": r.passed,
                    "plan_score": r.plan_score,
                    "file_localization_f1": r.grade.file_localization_f1,
                    "grounded_exploration": r.grade.grounded_exploration,
                    "symbol_recall": r.grade.symbol_recall,
                    "constraint_recall": r.grade.constraint_recall,
                    "step_order_ok": r.grade.step_order_ok,
                    "verify_cmd_ok": r.grade.verify_cmd_ok,
                    "mutation_violations": r.grade.mutation_violations,
                    "tool_turns": r.tool_turns,
                    "skill_loaded": r.skill_loaded,
                    "wall_ms": r.wall_ms,
                }
                for r in runs
            ],
        }
        print(
            f"\nSummary ({args.model}, plan/{summary['domain']}, {mode.value}): "
            f"pass={pass_total}/{len(tasks)}, mean_score={mean_score:.3f}, "
            f"mean_f1={mean_f1:.3f}, mutations={total_mutations}"
        )
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("w", encoding="utf-8") as f:
                for tr in runs:
                    f.write(json.dumps(dataclasses.asdict(tr), ensure_ascii=False) + "\n")
            if paired:
                pairs_path = args.out.with_suffix(".paired.jsonl")
                pairs_path.write_text("".join(json.dumps(row) + "\n" for row in paired), encoding="utf-8")
                summary["paired_builds"] = {
                    "builder": args.builder_model, "file": pairs_path.name,
                    "passes": {arm: sum(row["arms"][arm]["passed"] for row in paired)
                               for arm in paired[0]["arms"]},
                    "paired_deltas": [row["vs_no_plan"] for row in paired],
                }
            summary_path = args.out.with_suffix(".summary.json")
            summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            print(f"Wrote {args.out} and {summary_path}")
        return 0

    if args.command == "serve":
        import logging
        import signal

        from .dory_server import DoryHTTPServer, build_backend, parse_adapter_spec

        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        parsed_adapters = tuple(parse_adapter_spec(spec) for spec in args.adapters)
        backend = build_backend(
            backend=args.backend,
            model_dir=args.model_dir,
            s0_path=args.s0_path,
            s_offset_path=args.s_offset_path,
            lora_path=args.lora_path,
            adapters=parsed_adapters,
        )
        try:
            with DoryHTTPServer(args.host, args.port, backend) as srv:
                print(f"Serving Dory 2.0 on {args.host}:{args.port} (/v1, adapters={list(backend.adapters)})")
                srv.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")
        return 0

    if args.command == "train-dory":
        from .dory_train import DoryTrainConfig, load_and_train_dory

        tcfg = DoryTrainConfig(
            arm=args.arm,
            out_path=args.out,
            distill_path=args.distill_path,
            skill_path=args.skill_path,
            teacher_cache_path=args.teacher_cache,
            teacher_manual_path=args.teacher_manual,
            init_s0_path=args.init_s0,
            frozen_s0_path=args.frozen_s0,
            loss=args.loss,
            student_mode=args.student_mode,
            passes=args.passes,
            epochs=args.epochs,
            lr=args.lr,
            lora_lr=args.lora_lr,
            weight_decay=args.weight_decay,
            grad_accum=args.grad_accum,
            max_grad_norm=args.max_grad_norm,
            warmup_ratio=args.warmup_ratio,
            top_k=args.top_k,
            kl_temp=args.kl_temp,
            ce_weight=args.ce_weight,
            max_seq_len=args.max_seq_len,
            seed=args.seed,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_placement=args.lora_placement,
            lora_scope=args.lora_scope,
            snapshot_loop=args.snapshot_loop,
            grad_checkpoint=not args.no_grad_checkpoint,
            max_records=args.max_records,
        )
        meta = load_and_train_dory(args.model_dir, tcfg, device=args.device)
        print(
            f"Saved {meta['arm']} ({meta['adapter_kind']}) to {meta['out_path']} "
            f"[trainable={meta['total_trainable_params']:,} FP32 params / {meta['fp32_mib']} MiB]"
        )
        return 0

    if args.command == "export-opencode-sft":
        from .opencode_sft import (
            DEFAULT_REVISION,
            DEFAULT_SUBSETS,
            EmptySliceError,
            export_opencode_slice,
            iter_hf_streaming,
            iter_local_jsonl,
        )

        if args.local_jsonl:
            records = iter_local_jsonl(args.local_jsonl)
        else:
            subsets = tuple(args.subset) if args.subset else DEFAULT_SUBSETS
            records = iter_hf_streaming(dataset_id=args.dataset_id, subsets=subsets,
                                        revision=args.revision or DEFAULT_REVISION)
        if args.tokenizer.is_dir():
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
            if not tokenizer.chat_template:
                parser.error("A local HF tokenizer must supply the runtime chat template")
        else:
            from tokenizers import Tokenizer
            tokenizer = Tokenizer.from_file(str(args.tokenizer))
        try:
            res = export_opencode_slice(
                records, tokenizer=tokenizer, slice_name=args.slice, train_out=args.train_out,
                holdout_out=args.holdout_out, max_train=args.max_train, max_holdout=args.max_holdout,
                holdout_fraction=args.holdout_fraction, max_seq_len=args.max_seq_len, salt=args.salt,
                require_plan_json=args.require_plan_json,
            )
        except EmptySliceError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(
            f"Exported {res.slice_name}: train={res.train_count} ({res.train_path}, sha256={res.train_sha256[:12]}), "
            f"holdout={res.holdout_count} ({res.holdout_path}, sha256={res.holdout_sha256[:12]}), "
            f"funnel={json.dumps(res.funnel, sort_keys=True)}"
        )
        return 0

    if args.command == "train-nemotron":
        from .nemotron_train import NemotronTrainConfig, load_and_train_nemotron

        ncfg = NemotronTrainConfig(
            arm=args.arm,
            out_path=args.out,
            distill_path=args.distill_path,
            skill_path=args.skill_path,
            teacher_cache_path=args.teacher_cache,
            teacher_manual_path=args.teacher_manual,
            init_s0_path=args.init_s0,
            frozen_s0_path=args.frozen_s0,
            loss=args.loss,
            student_mode=args.student_mode,
            epochs=args.epochs,
            lr=args.lr,
            lora_lr=args.lora_lr,
            weight_decay=args.weight_decay,
            grad_accum=args.grad_accum,
            max_grad_norm=args.max_grad_norm,
            warmup_ratio=args.warmup_ratio,
            top_k=args.top_k,
            kl_temp=args.kl_temp,
            ce_weight=args.ce_weight,
            max_seq_len=args.max_seq_len,
            seed=args.seed,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_placement=args.lora_placement,
            grad_checkpoint=not args.no_grad_checkpoint,
            max_records=args.max_records,
        )
        meta = load_and_train_nemotron(args.model_dir, ncfg, device=args.device)
        print(
            f"Saved {meta['arm']} ({meta['adapter_kind']}) to {meta['out_path']} "
            f"[trainable={meta['total_trainable_params']:,} FP32 params / {meta['fp32_mib']} MiB]"
        )
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
