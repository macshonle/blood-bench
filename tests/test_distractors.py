"""Inspect run payloads locally, including retries, without contacting an endpoint."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

from blood_bench import cli, opencode, runner
from blood_bench.catalog import get_tasks
from blood_bench.schema import CommandOutcome, ContextMode, GradeResult, Split


@pytest.mark.parametrize("make", [runner.build_messages, opencode.build_opencode_messages])
@pytest.mark.parametrize("mode", [ContextMode.NO_ANCHOR, ContextMode.TINY_ANCHOR])
def test_distractor_only_precedes_user_task(make, mode):
    task = get_tasks(Split.EVAL)[0]
    base = make(task, mode)
    assert make(task, mode, distractor_tokens=0) == base
    assert base[1]["content"].startswith("Task: ")
    previous = ""
    for n in (2048, 4096):
        prefix = runner.distractor_prefix(n)
        assert prefix.startswith(previous.rstrip()) and len(prefix) > len(previous)
        assert prefix.endswith("\n\n") and "blood" not in prefix.casefold()
        assert len(prefix.strip().splitlines()) == 1 + n // 16
        assert make(task, mode, distractor_tokens=n) == [
            base[0], {"role": "user", "content": prefix + base[1]["content"]},
        ]
        previous = prefix


def test_local_dory_prompt_token_deltas():
    from tokenizers import Tokenizer
    from blood_bench.dory_server import render_dory_chat

    path = Path("../dory2/model/tokenizer.json")
    if not path.is_file():
        pytest.skip("Dory tokenizer is external to the public fixtures")
    tok = Tokenizer.from_file(str(path))
    task = get_tasks(Split.EVAL)[0]
    for mode in (ContextMode.NO_ANCHOR, ContextMode.TINY_ANCHOR):
        def count(n):
            messages = runner.build_messages(task, mode, distractor_tokens=n)
            return len(tok.encode(render_dory_chat(messages), add_special_tokens=False).ids)

        for n in (2048, 4096):
            assert count(n) - count(0) == n


@pytest.mark.parametrize("harness", ["direct", "opencode"])
def test_run_reuses_one_prefix_and_records_digest(harness, tmp_path, monkeypatch):
    requests = []
    task = get_tasks(Split.EVAL)[0]

    def direct(**kwargs):
        requests.append(copy.deepcopy(kwargs["messages"]))
        return "candidate"

    def tools(**kwargs):
        requests.append(copy.deepcopy(kwargs["messages"]))
        read = {"id": "one", "function": {"name": "read", "arguments": {"path": "main.blood"}}}
        return opencode.ModelTurn("", [read] if len(requests) == 1 else [])

    def grade(*args, **kwargs):
        return GradeResult(task.id, True, len(requests) > 1, None, "retry", 0)

    monkeypatch.setattr(cli, "chat_complete_rich", direct)
    monkeypatch.setattr(cli, "chat_complete_tools", tools)
    monkeypatch.setattr(cli, "get_tasks", lambda **kw: [task])
    monkeypatch.setattr(cli, "preflight", lambda *_: CommandOutcome((), 0, "blood 0.0.28 (#43475fb3)", "", 1))
    monkeypatch.setattr("blood_bench.telemetry.probe_server_health", lambda *_: None)
    monkeypatch.setattr(runner, "grade_solution", grade)
    monkeypatch.setattr(opencode, "grade_solution", grade)
    out = tmp_path / "trial.jsonl"
    args = ["run", "--harness", harness, "--base-url", "http://unused.invalid", "--model", "fixture",
            "--distractor-tokens", "2048", "--out", str(out)]
    assert cli.main(args) == 0
    prefix = runner.distractor_prefix(2048)
    summary = json.loads(out.with_suffix(".summary.json").read_text())
    assert summary["distractor_tokens"] == 2048
    assert summary["distractor_sha256"] == hashlib.sha256(prefix.encode()).hexdigest()
    assert len(requests) == 2
    for messages in requests:
        assert messages[1]["content"].startswith(prefix + "Task: ")
        assert sum((m.get("content") or "").count(prefix) for m in messages) == 1


def test_negative_distractor_size_rejected_before_run():
    with pytest.raises(ValueError):
        runner.distractor_prefix(-1)
    with pytest.raises(SystemExit) as exc:
        cli.main(["run", "--base-url", "http://unused.invalid", "--model", "fixture", "--distractor-tokens", "-1"])
    assert exc.value.code == 2
