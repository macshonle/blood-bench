"""Exercise all four matched builder arms with actual isolated Python tests."""

import json

from blood_bench import cli
from blood_bench.opencode import ModelTurn
from blood_bench.plan_tasks import get_plan_tasks


def test_paired_build_saved_and_graded_without_planner_oracle(monkeypatch, tmp_path):
    task = get_plan_tasks(language="python")[0]
    monkeypatch.setattr(cli, "get_plan_tasks", lambda **kw: [task])
    monkeypatch.setattr("blood_bench.telemetry.probe_server_health", lambda *_: None)
    candidate = "unparseable candidate, still evaluate downstream"
    calls = []

    def complete(**request):
        if request["model"] == "planner":
            return ModelTurn(candidate, [], prompt_tokens=7, completion_tokens=2)
        assert request["model"] == "builder"
        messages = request["messages"]
        assert len(messages) == 2
        assert task.hidden_tests not in str(messages)
        calls.append((request["max_tokens"], request["seed"], messages[0]["content"]))
        writes = []
        if candidate in messages[1]["content"]:
            writes = [{"function": {"name": "write", "arguments": {"path": p, "content": text}}}
                      for p, text in task.reference_files]
        return ModelTurn("", writes, prompt_tokens=12, completion_tokens=4,
                         effective_max_tokens=request["max_tokens"])

    monkeypatch.setattr(cli, "chat_complete_tools", complete)
    out = tmp_path / "run.jsonl"
    rc = cli.main(["run-plan", "--base-url", "https://unused.invalid", "--model", "planner",
                   "--builder-model", "builder", "--builder-max-turns", "1", "--out", str(out)])
    assert rc == 0
    assert len(calls) == 4 and len(set(calls)) == 1
    paired = json.loads(out.with_suffix(".paired.jsonl").read_text())
    assert set(paired["order"]) == {"no_plan", "candidate_plan", "echo_plan", "reference_plan"}
    assert paired["vs_no_plan"] == {"candidate_plan": 1, "reference_plan": 0, "echo_plan": 0}
    arms = paired["arms"]
    assert arms["no_plan"]["plan"] == arms["no_plan"]["diff"] == ""
    assert arms["echo_plan"]["plan"] and arms["reference_plan"]["plan"]
    assert arms["candidate_plan"]["plan"] == candidate
    assert "+++ b/" in arms["candidate_plan"]["diff"]
    assert arms["candidate_plan"]["total_tokens"] == 25
    assert json.loads(out.with_suffix(".summary.json").read_text())["paired_builds"]["passes"]["candidate_plan"] == 1
