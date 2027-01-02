"""Reconcile run summaries with saved attempts and the actual request payloads."""

import io
import json
from unittest.mock import patch

import pytest

from blood_bench import cli
from blood_bench.opencode import ModelTurn
from blood_bench.schema import GradeResult


def test_control_summary_counts_finish_reasons(tmp_path, monkeypatch):
    tasks = cli.get_control_tasks("python")[:4]
    reasons = ["stop", "length", "", "stop"]
    turns = iter(ModelTurn("", [], finish_reason=reason) for reason in reasons)
    monkeypatch.setattr(cli, "get_control_tasks", lambda lang: tasks)
    monkeypatch.setattr(cli, "chat_complete_tools", lambda **kwargs: next(turns))
    monkeypatch.setattr("blood_bench.telemetry.probe_server_health", lambda *_: None)
    monkeypatch.setattr("blood_bench.control_tasks._grade_control_files",
                        lambda t, *a, **kw: GradeResult(t.id, True, True, None, "", 1))
    out = tmp_path / "control.jsonl"
    assert cli.main(["run-control", "--model", "fixture", "--base-url", "https://unused.invalid",
                     "--out", str(out)]) == 0
    summary = json.loads(out.with_suffix(".summary.json").read_text())
    rows = list(map(json.loads, out.read_text().splitlines()))
    assert [a["finish_reason"] for r in rows for a in r["attempts"]] == reasons
    assert summary["finish_reasons"] == {"stop": 2, "length": 1, "unknown": 1}
    assert [r["finish_reasons"] for r in summary["per_task"]] == [["stop"], ["length"], [], ["stop"]]


@pytest.mark.parametrize("model,limit,temp", [("gpt-6-fixture", 4096, None), ("local", 128, 0.25)])
def test_confirm_metadata_and_criteria(tmp_path, monkeypatch, model, limit, temp):
    requests = []

    def respond(req, **kwargs):
        requests.append(json.loads(req.data))
        return io.BytesIO(b'{"choices":[{"message":{"content":"stop"},"finish_reason":"stop"}]}')

    # Exercise HTTP serialization and the entire run loop without network or inference.
    monkeypatch.setattr("urllib.request.urlopen", respond)
    monkeypatch.setattr("blood_bench.telemetry.probe_server_health", lambda *_: None)
    monkeypatch.setattr("blood_bench.opencode.grade_shadow_pair", lambda *a, **k: None)
    monkeypatch.setattr("blood_bench.opencode.grade_solution",
                        lambda t, *a, **kw: GradeResult(t.id, True, False, True, "assert", 1, True))
    out = tmp_path / "results.jsonl"
    with patch.object(cli, "check_pinned_blood_version", return_value=True), \
         patch.object(cli, "preflight", ok=True) as preflight:
        preflight.return_value.stdout = "fixture"
        assert cli.main(["run", "--preset", "confirm8", "--harness", "opencode",
                         "--model", model, "--base-url", "https://unused.invalid",
                         "--max-tokens", "128", "--temperature", "0.25", "--out", str(out)]) == 0
    summary = json.loads(out.with_suffix(".summary.json").read_text())
    rows = list(map(json.loads, out.read_text().splitlines()))
    assert summary["split"] == "confirm"
    assert len(summary["harness_sha256"]) == len(summary["fixtures_sha256"]) == 64
    assert set(summary["family_ids"]) == {r["task_id"] for r in rows}
    assert summary["total_tokens"] == summary["total_prompt_tokens"] + summary["total_completion_tokens"]
    assert len(rows) == len(requests) == summary["total"] == 8
    assert summary["finish_reasons"] == {"stop": 8}
    assert summary["pass_total"] == sum(row["passed"] for row in rows)
    assert summary["criteria_at_1"] is None
    for row, req in zip(rows, requests, strict=True):
        assert row["split"] == summary["split"]
        attempt = row["attempts"][0]
        assert summary["effective_max_tokens"] == attempt["effective_max_tokens"] == limit
        assert limit == req.get("max_completion_tokens", req.get("max_tokens"))
        assert summary["effective_temperature"] == attempt["effective_temperature"] == temp
        assert temp == req.get("temperature")
        assert attempt["grade"]["criteria"]["functional_correctness"] == "fail"
