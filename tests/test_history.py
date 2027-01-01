"""Reconcile the historical results in STUDY.md with local, untracked run artifacts.

These checks describe old observations. They never call a model or apply today's
grader to legacy submissions. Tests needing private artifacts skip on a fresh clone.
"""

import hashlib
import json
from math import comb
from pathlib import Path

import pytest

RUNS = Path(__file__).resolve().parents[1] / "runs"
ADAPTERS = RUNS / "wave1_adapters" / "adapters"


def _read_run(name: str):
    path = RUNS / name
    summary = path.with_suffix(".summary.json")
    source = path.with_suffix(".jsonl")
    if not summary.exists() or not source.exists():
        pytest.skip(f"Missing local historical run {name}")
    s = json.loads(summary.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    assert s["total"] == len(rows) == len({r["task_id"] for r in rows})
    assert s["pass_total"] == sum(r["passed"] for r in rows)
    if s.get("harness") == "direct":
        assert s["pass_at_1"] == sum(r["passed"] and len(r["attempts"]) == 1 for r in rows)
    for field in ("prompt_tokens", "completion_tokens"):
        if "total_" + field in s:
            assert s["total_" + field] == sum(a[field] for r in rows for a in r.get("attempts", [r]))
    return s, rows


def test_luna_harness_identity_and_edits() -> None:
    direct, _ = _read_run("luna/eval_full_skill")
    assert (direct["harness"], direct["mode"], direct["max_repairs"]) == ("direct", "full_skill", 2)
    assert (direct["pass_at_1"], direct["pass_total"], direct["total"]) == (12, 15, 15)
    build, rows = _read_run("luna_t24/eval_opencode")
    assert (build["harness"], build["mode"], build["max_turns"]) == ("opencode", "tiny_anchor", 24)
    assert build["skill_tool_enabled"] and sum(r["skill_loaded"] for r in rows) == 15
    assert (build["pass_total"], build["total"]) == (14, 15)
    assert sum(r["edit_successes"] for r in rows if not r["passed"]) == 15
    assert sum(r["edit_successes"] for r in rows) == 20


def test_confirm_is_observed_and_skill_costs_are_paired() -> None:
    legacy = ["luna/confirm_" + label for label in ("full_skill", "no_context", "tiny_anchor")]
    for folder in ("luna", "luna_t24", "dory_mlx_t24"):
        legacy.extend(f"{folder}/confirm_opencode{suffix}" for suffix in ("", "_noskill"))
    observed = [_read_run(name)[1] for name in legacy]
    assert sum(map(len, observed)) == 72
    tasks = {r["task_id"] for r in observed[0]}
    assert len(tasks) == 8 and all(t.startswith("confirm-") for t in tasks)
    assert all({r["task_id"] for r in rows} == tasks for rows in observed)

    paired = {}
    for enabled, prompt, total in [(True, 369_992, 372_996), (False, 64_666, 67_298)]:
        suffix = "" if enabled else "_noskill"
        luna, _ = _read_run(f"luna_t24/confirm_opencode{suffix}")
        assert luna["skill_tool_enabled"] is enabled and luna["pass_total"] == 8
        assert luna["total_prompt_tokens"] == prompt
        assert prompt + luna["total_completion_tokens"] == total
        dory, rows = _read_run(f"dory_mlx_t24/confirm_opencode{suffix}")
        assert dory["skill_tool_enabled"] is enabled
        assert dory["mode"] == luna["mode"] == "no_anchor"
        assert dory["max_turns"] == luna["max_turns"] == 24
        paired[enabled] = {r["task_id"]: r["passed"] for r in rows}
    assert (sum(paired[True].values()), sum(paired[False].values())) == (5, 3)
    changed = [t for t in tasks if paired[True][t] != paired[False][t]]
    assert set(changed) == {"confirm-author-port-range", "confirm-guard-temp-band"}
    n = len(changed)
    wins = sum(paired[True][t] for t in changed)
    two_sided = 2 * sum(comb(n, k) for k in range(min(wins, n - wins) + 1)) / 2**n
    assert two_sided == 0.50


def test_historical_controls_and_plan_revision() -> None:
    luna, _ = _read_run("luna_t24/control_opencode")
    dory, _ = _read_run("dory_mlx_t24/control_opencode")
    assert (luna["pass_total"], dory["pass_total"]) == (8, 7)
    plan, _ = _read_run("plan_dory_frozen_tiny")
    assert (plan["pass_total"], plan["total"]) == (5, 8)


def test_legacy_criteria_were_coupled() -> None:
    # Read the recorded flags directly. Reconstructing the current GradeResult
    # would give historical booleans the semantics of the new grading protocol.
    names = [f"luna/{split}_{mode}" for split in ("eval", "confirm")
             for mode in ("no_context", "full_skill", "tiny_anchor", "opencode")]
    names += ["luna/confirm_opencode_noskill", "luna_t24/eval_opencode"]
    names += [f"{folder}/confirm_opencode{suffix}" for folder in ("luna_t24", "dory_mlx_t24")
              for suffix in ("", "_noskill")]
    grades = [a["grade"] for name in names for row in _read_run(name)[1] for a in row["attempts"]]
    assert len(grades) == 196
    assert all(g["negative_rejects_ok"] == (g["failure_stage"] == "passed") for g in grades)
    assert sum(g["failure_stage"] == "interface" for g in grades) == 1


def test_wave1_metadata_and_corpus_identity() -> None:
    pack = RUNS / "blood_v0_0_28_distill.jsonl"
    if not pack.exists() or not ADAPTERS.is_dir():
        pytest.skip("Missing Wave 1 pack or adapter metadata")
    digest = hashlib.sha256(pack.read_bytes()).hexdigest()
    assert digest == "f7fc252c19440c5228764d9d81a78e2e3e39a6543741f765283eae8a60dd6861"
    assert len(pack.read_text(encoding="utf-8").splitlines()) == 40
    losses = {}
    for path in sorted(ADAPTERS.glob("*.meta.json")):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if "epochs_log" not in metadata:
            continue
        assert metadata["distill_sha256"] == digest
        assert (metadata["num_records"], metadata["epochs"], metadata["steps"]) == (40, 6, 60)
        assert {epoch["target_tokens"] for epoch in metadata["epochs_log"]} == {9389}
        losses[metadata["arm"]] = metadata["epochs_log"][-1]["mean_loss"]
    assert losses == {"d": 0.05760, "o": 0.06969, "o+d": 0.07074, "s0": 0.06780, "s0+o": 0.07048}


@pytest.mark.parametrize("arm,erank,k90", [("s0_blood", 10.57, 11.52), ("s0_snapshot", 5.03, 5.36), ("o_blood", 17.55, 17.26)])
def test_wave1_spectral_summary(arm, erank, k90) -> None:
    checkpoint = ADAPTERS / f"{arm}.safetensors"
    if not checkpoint.exists():
        pytest.skip(f"Missing local checkpoint {arm}")
    np = pytest.importorskip("numpy")
    from scripts.inspect_s0 import _extract_state_tensors, analyze_site

    tensors, _, _ = _extract_state_tensors(checkpoint)
    stats = [analyze_site(x) for x in tensors.values()]
    for key, expected in [("mean_head_erank", erank), ("mean_head_k90", k90)]:
        assert np.mean([s[key] for s in stats]) == pytest.approx(expected, abs=0.01)
    if arm == "s0_blood":
        heads = np.concatenate(list(tensors.values()), axis=0)
        assert heads.shape == (1056, 32, 64)
        assert np.count_nonzero(np.linalg.matrix_rank(heads) == 32) == 1054
