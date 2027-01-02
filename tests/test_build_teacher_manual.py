"""Exercise manual assembly with synthetic source files and an offline tokenizer."""

import hashlib
import json

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from blood_bench.catalog import get_tasks
from blood_bench.control_tasks import get_control_tasks
from blood_bench.plan_tasks import get_plan_tasks
from blood_bench.schema import Split
from scripts import build_teacher_manual as manual


@pytest.fixture
def sources(tmp_path):
    vendor = tmp_path / "vendor"
    (vendor / "references").mkdir(parents=True)
    (vendor / "examples").mkdir()
    (vendor / "SKILL.md").write_bytes(
        b"# Guide\r\n## Install\r\nOmit this\r\n### Details\r\nAnd this\r\n## Keep\r\n"
    )
    for name in ("language", "traps", "errors", "packages"):
        (vendor / f"references/{name}.md").write_text(f"# {name} résumé\n", encoding="utf-8")
    for name in (*manual.EXAMPLES, "kqueue_server", "extra"):
        (vendor / f"examples/{name}.blood").write_text(f"namespace example_{name}\n", encoding="utf-8")
    entries = [f"fn std.{module}.{name}<T>()" for module, keys in manual.SIGNATURES.items()
               for name in keys.split()]
    entries.extend(["fn other.unrelated() -> std.text.Pair", "fn std.text.find_unrelated()"])
    (vendor / "std.sig").write_text("\n".join(entries), encoding="utf-8")
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return vendor, tokenizer, tmp_path / "runs" / "teacher_manual.md"


def test_manual_cli_reproducible_and_screened_as_written(sources, monkeypatch, capsys):
    vendor, tokenizer, out = sources
    path = vendor.parent / "tokenizer.json"
    tokenizer.enable_truncation(max_length=4)
    tokenizer.save(str(path))
    tokenizer.no_truncation()
    screened = []

    def screen(records, ngram):
        screened.append((records, ngram))
        return []

    monkeypatch.setattr(manual, "check_records_eval_overlap", screen)
    args = ["--vendor", str(vendor), "--tokenizer", str(path), "--out", str(out)]
    manual.main(args)
    report = json.loads(capsys.readouterr().out)
    data = out.read_bytes()
    text = data.decode("utf-8")
    assert screened == [([("teacher_manual", text)], 12)]
    assert text.startswith("# Guide\n## Keep\n") and "\r" not in text
    assert "packages" not in text and "example_extra" not in text and "unrelated" not in text
    assert text.index("language résumé") < text.index("traps résumé") < text.index("errors résumé")
    assert text.count("```blood\n") == 14
    for name in (*manual.EXAMPLES, "kqueue_server"):
        assert f"## `{name}.blood`" in text and f"namespace example_{name}\n" in text
    for module in ("text", "bytes", "num", "sort", "json", "path", "mem", "sys", "rand"):
        assert f"fn std.{module}." in text and f"std.{module}" in report["sections"]
    assert report["total_bytes"] == len(data) == sum(s["bytes"] for s in report["sections"].values())
    assert report["total_tokens"] == len(tokenizer.encode(text, add_special_tokens=False).ids)
    assert all(s["tokens"] > 0 for s in report["sections"].values())
    assert report["sha256"] == hashlib.sha256(data).hexdigest()
    manual.main(args)
    assert out.read_bytes() == data and json.loads(capsys.readouterr().out) == report


def test_budget_only_drops_optional_example(sources):
    vendor, tokenizer, out = sources
    large = "word " * manual.MAX_TOKENS
    (vendor / "examples/kqueue_server.blood").write_text(large, encoding="utf-8")
    report = manual.build_manual(vendor, tokenizer, out)
    assert "examples/kqueue_server.blood" not in report["sections"]
    assert out.read_bytes().count(b"```blood\n") == 13
    previous = out.read_bytes()
    (vendor / "examples/tour.blood").write_text(large, encoding="utf-8")
    with pytest.raises(ValueError, match="exceed"):
        manual.build_manual(vendor, tokenizer, out)
    assert out.read_bytes() == previous


def test_missing_signature_cannot_silently_drop_a_module(sources):
    vendor, tokenizer, out = sources
    index = vendor / "std.sig"
    index.write_text(index.read_text(encoding="utf-8").replace("std.sort.", "other."), encoding="utf-8")
    with pytest.raises(ValueError, match="std.sort.sort_by_key"):
        manual.build_manual(vendor, tokenizer, out)
    assert not out.exists()


@pytest.mark.parametrize("task", [
    get_tasks(Split.EVAL)[0], get_tasks(Split.CONFIRM)[0], get_plan_tasks()[0], get_control_tasks()[0],
], ids=lambda task: task.id)
def test_heldout_overlap_aborts_before_write(sources, task):
    vendor, tokenizer, out = sources
    (vendor / "references/language.md").write_text(task.prompt, encoding="utf-8")
    with pytest.raises(ValueError, match="held-out overlap"):
        manual.build_manual(vendor, tokenizer, out)
    assert not out.exists()
