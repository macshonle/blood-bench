"""Build the two hash-locked v3 interventions from local, untracked inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

from blood_bench.catalog import heldout_family_ids
from blood_bench.dory_server import render_dory_chat
from blood_bench.families import QUARANTINED_PARENTS
from blood_bench.opencode import OPENCODE_TOOLS
from blood_bench.runner import PINNED_BLOOD_BUILD, PINNED_BLOOD_VERSION, export_distill_pack

LOCK = Path(__file__).with_name("distill_v3.lock.json")
MAX_STUDENT_TOKENS = 2048


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def input_manifest(vendor: Path, corpus: Path, tokenizer: Path) -> dict:
    files = {
        "tokenizer.json": digest(tokenizer),
        "SKILL.md": digest(vendor / "SKILL.md"),
        "mutations.tsv": digest(corpus / "mutations.tsv"),
    }
    for root in (vendor / "examples", corpus / "programs"):
        for path in sorted(root.rglob("*.blood")):
            files[path.relative_to(root.parent).as_posix()] = digest(path)
    return {"blood": f"{PINNED_BLOOD_VERSION} (#{PINNED_BLOOD_BUILD})", "sha256": files}


def token_counts(row: dict, tokenizer) -> tuple[int, int]:
    """Use the exact nonthinking Dory training renderer, including all Build tools."""
    prompt = render_dory_chat(row["student_messages"], tools=row.get("tools"))
    target = row["target_completion"].strip() + "<|im_end|>\n"
    target_tokens = len(tokenizer.encode(target, add_special_tokens=False).ids)
    return len(tokenizer.encode(prompt, add_special_tokens=False).ids) + target_tokens, target_tokens


def split_packs(rows: list[dict], tokenizer, out_dir: Path) -> dict:
    """Retain identical language rows in both arms and drop entire oversized examples."""
    blocked = heldout_family_ids() | QUARANTINED_PARENTS.keys()
    drops = Counter()
    accepted = []
    for row in rows:
        if row["split"] != "train" or not row["family_id"]:
            raise ValueError(f"Unexpected split or missing family for {row['id']}")
        if row["family_id"] in blocked:
            drops["family"] += 1
            continue
        is_edit = row["kind"].startswith("opencode_")
        if is_edit:
            if row.get("tools") != OPENCODE_TOOLS or "<function=edit>" not in row["target_completion"]:
                raise ValueError(f"Invalid mixed example {row['id']}")
        elif "tools" in row or "<tool_call>" in json.dumps(row):
            raise ValueError(f"Tool supervision in language example {row['id']}")
        total, target = token_counts(row, tokenizer)
        if total > MAX_STUDENT_TOKENS:
            drops[row["kind"]] += 1
            continue
        accepted.append((row, is_edit, total, target))

    packs = {}
    for name, label in (("lang", "language_only"), ("mixed", "mixed")):
        subset = [item for item in accepted if name == "mixed" or not item[1]]
        num_edits = sum(is_edit for _, is_edit, _, _ in subset)
        if not subset or (name == "mixed" and not num_edits):
            raise ValueError(f"No usable supervision for {label}")
        path = out_dir / f"distill_v3_{name}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for row, *_ in subset:
                stream.write(json.dumps({**row, "intervention": label}, ensure_ascii=False) + "\n")
        packs[path.name] = {
            "sha256": digest(path),
            "records": len(subset),
            "by_kind": dict(Counter(r["kind"] for r, *_ in subset)),
            "families": len({r["family_id"] for r, *_ in subset}),
            "max_student_tokens": max(total for _, _, total, _ in subset),
            "target_tokens": sum(target for _, _, _, target in subset),
            "edit_target_tokens": sum(target for _, is_edit, _, target in subset if is_edit),
        }
    return {"packs": packs, "dropped_after_verification": dict(drops)}


def rebuild(
    *, vendor: Path, corpus: Path, tokenizer_path: Path, out_dir: Path, blood_cmd: str,
    lock: Path = LOCK, refresh_lock: bool = False,
) -> dict:
    from tokenizers import Tokenizer

    inputs = input_manifest(vendor, corpus, tokenizer_path)
    expected = None if refresh_lock else json.loads(lock.read_text(encoding="utf-8"))
    if expected is not None and inputs != expected["inputs"]:
        raise ValueError("Distill v3 input manifest changed. Restore pinned inputs before rebuilding.")
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        stage = Path(tmp)
        raw = stage / "verified.jsonl"
        export_distill_pack(
            raw,
            skill_path=vendor / "SKILL.md",
            source_dirs=(vendor / "examples", corpus / "programs"),
            mutations_path=corpus / "mutations.tsv",
            blood_cmd=blood_cmd,
        )
        records = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines()]
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        report = {"inputs": inputs, **split_packs(records, tokenizer, stage)}
        if expected is not None and expected != report:
            raise ValueError("Distill v3 outputs differ from the lock. No packs were promoted.")
        if refresh_lock:
            lock.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        for name in report["packs"]:
            (stage / name).replace(out_dir / name)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vendor", type=Path, default=Path("vendor/blood"))
    parser.add_argument("--corpus", type=Path, default=Path("runs/blood_corpus_v2"))
    parser.add_argument("--tokenizer", dest="tokenizer_path", type=Path, default=Path("../dory2/model/tokenizer.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs"))
    parser.add_argument("--blood-cmd", default="blood")
    parser.add_argument("--refresh-lock", action="store_true", help="Explicitly accept new input/output hashes")
    result = rebuild(**vars(parser.parse_args()))
    print(json.dumps(result["packs"], indent=2))


if __name__ == "__main__":
    main()
