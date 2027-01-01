"""Regression tests for the corpus validity audit, using public synthetic inputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from blood_bench import runner
from blood_bench.catalog import get_tasks, heldout_family_ids
from blood_bench.dory_server import parse_dory_tool_calls
from blood_bench.opencode import OPENCODE_TOOLS
from blood_bench.schema import Split
from scripts.build_distill_v3 import rebuild, split_packs, token_counts


def test_docs_and_attributes_stay_with_their_declaration() -> None:
    source = """namespace demo

/// The unit.
@derive(Copy)
pub struct Unit { one: u64 }

/// Get the increment.
pub fn next(x: Unit) -> u64 { x.one + 1 }

/// Read the counter.
pub fn read(n: u64) -> u64 needs { Clock } fails { Invalid } {
    // a comment with braces } {
    let value = Clock.now()
    value + n
}
"""
    chunks = runner._chunk_blood_source(source, max_chunk_chars=65)
    assert len(chunks) == 3
    assert "/// The unit.\n@derive(Copy)\npub struct Unit" in chunks[0]
    assert "/// Get the increment.\npub fn next" in chunks[1]
    assert "/// Read the counter.\npub fn read" in chunks[2]
    name, full, stub = runner._extract_first_fn_span(chunks[-1])
    assert name == "read"
    assert full.endswith("value + n\n}")
    assert "needs { Clock } fails { Invalid } {" in stub


def test_teacher_and_extra_doc_cannot_contain_heldout_reference(tmp_path: Path) -> None:
    skill = tmp_path / "SKILL.md"
    skill.write_text("Write Blood code.")
    leak = tmp_path / "leak.md"
    leak.write_text(get_tasks(Split.CONFIRM)[0].reference_solution)
    path = tmp_path / "out.jsonl"
    for args in (dict(skill_path=leak), dict(skill_path=skill, extra_docs=(leak,))):
        with pytest.raises(RuntimeError, match="overlap"):
            runner.export_distill_pack(path, **args)
    assert not path.exists()


@pytest.fixture
def small_corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    # Keep the real compiler, catalogs and overlap index, but compile only these test programs.
    monkeypatch.setattr(runner, "get_tasks", lambda split: [])
    monkeypatch.setattr(runner, "ANTI_RUST_REPAIRS", ())
    programs = tmp_path / "programs"
    programs.mkdir()
    (tmp_path / "examples").mkdir()
    (tmp_path / "SKILL.md").write_text("Write Blood code.")
    (programs / "increment.blood").write_text("""namespace increment

/// Add one.
pub fn inc(v: u64) -> u64 {
    let value = v + 1
    value
}

test "increment" {
    assert inc(0) == 1
}
""")
    (tmp_path / "mutations.tsv").write_text(
        "increment|let value = v + 1|let mut value = v + 1\n"
        "byte_matches|must be quarantined|before mutation\n"
    )
    for name in (
        "bytes", "idioms", "ints", "kqueue_server", "smoke", "byte_matches",
        "seat_counts", "collision_groups", "build_waves", "stride_views",
        "port_bytes", "recent_samples", "thermostat",
    ):
        (programs / f"{name}.blood").write_text("deliberately not a valid module")
    tok = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer_path = tmp_path / "tokenizer.json"
    tok.save(str(tokenizer_path))
    return dict(vendor=tmp_path, corpus=tmp_path, tokenizer_path=tokenizer_path,
                out_dir=tmp_path, blood_cmd="blood", lock=tmp_path / "lock.json")


def test_clean_rebuild_and_runtime_edit_replay(small_corpus: dict, tmp_path: Path) -> None:
    report = rebuild(**small_corpus, refresh_lock=True)
    assert rebuild(**small_corpus) == report
    language, mixed = [
        [json.loads(line) for line in (tmp_path / f"distill_v3_{label}.jsonl").read_text().splitlines()]
        for label in ("lang", "mixed")
    ]
    assert len(language) == 2 and len(mixed) == 4
    assert {r["family_id"] for r in mixed} == {"increment"}
    assert not heldout_family_ids().intersection(r["family_id"] for r in mixed)
    assert all(r["intervention"] == "language_only" and "tools" not in r for r in language)
    assert "<tool_call>" not in json.dumps(language)
    assert all(r["intervention"] == "mixed" for r in mixed)
    assert all("cache directory" not in str(r) for r in mixed)
    edits = [r for r in mixed if "tools" in r]
    assert len(edits) == 2
    tok = Tokenizer.from_file(str(small_corpus["tokenizer_path"]))
    for row in edits:
        assert row["tools"] == OPENCODE_TOOLS
        assert row["student_messages"][-1]["role"] == "tool"
        assert "block only" not in row["student_messages"][0]["content"]
        _, calls, _ = parse_dory_tool_calls(row["target_completion"], OPENCODE_TOOLS)
        args = json.loads(calls[0]["function"]["arguments"])
        assert set(args) == {"path", "oldString", "newString"}
        assert token_counts(row, tok)[0] > token_counts({**row, "tools": None}, tok)[0]
    over = dict(edits[0], id="long")
    over["student_messages"] = [{"role": "user", "content": "word " * 2048}]
    assert split_packs([*mixed, over], tok, tmp_path)["packs"] == report["packs"]
    (tmp_path / "SKILL.md").write_text("Unexpected change")
    with pytest.raises(ValueError, match="input manifest"):
        rebuild(**small_corpus)


def test_broken_standalone_and_broken_post_edit_never_publish(small_corpus: dict, tmp_path: Path) -> None:
    path = tmp_path / "old.jsonl"
    path.write_text("preserve existing pack\n")
    bad = "namespace broken\n/// detached"
    (tmp_path / "programs" / "broken.blood").write_text(bad)
    with pytest.raises(RuntimeError, match="Rejected export src-broken"):
        runner.export_distill_pack(
            path, skill_path=tmp_path / "SKILL.md", source_dirs=(tmp_path / "programs",),
        )
    assert path.read_text() == "preserve existing pack\n"

    # A unique, replayable edit can still leave a broken program.
    row = runner._distill_edit(
        {"id": "broken", "kind": "source_chunk", "manifest": runner.PACKAGE_MANIFEST,
         "fixed_sha256": hashlib.sha256((bad + "\n").encode()).hexdigest()},
        "namespace broken\n// before", "// before", "/// detached", "Fix it", "Write Blood code.",
    )
    with pytest.raises(RuntimeError, match="Rejected export opencode-broken"):
        runner._check_distill_row(row, ("blood",))
