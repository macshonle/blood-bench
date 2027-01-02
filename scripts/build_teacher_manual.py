"""Assemble and screen a local Blood teacher manual without loading model weights.

    uv run python scripts/build_teacher_manual.py --out runs/teacher_manual.md

Keep the vendored sources and the generated manual outside Git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from tokenizers import Tokenizer

from blood_bench.catalog import check_records_eval_overlap

MAX_TOKENS = 45_000
EXAMPLES = {
    "tour": "Types, generics and failures",
    "idioms": "Derives, defaults, loops and callbacks",
    "ints": "Integer operators and conversions",
    "bytes": "Grouping raw input into a byte buffer",
    "defer": "Cleanup on normal and failing exits",
    "filter": "Testing a line filter without I/O",
    "io": "Reading stdin and serving TCP requests",
    "memfs": "Testing with in-memory services",
    "top3": "Parsing, aggregating and sorting scores",
    "concurrency": "Task groups, cancellation and joins",
    "smoke": "Options, guards, closures and scans",
    "byte_keys": "Counting words with borrowed byte keys",
    "par_bytes_tests": "Byte slices and parallel mapping",
}

# Select whole definitions by qualified name. A mention in a parameter or
# return type must never pull in an unrelated declaration from the index.
SIGNATURES = {
    "text": "len byte concat push find contains starts_with ends_with strip_prefix strip_suffix "
            "trim replace lines Pair split_once split split_whitespace join from_utf8 chars char_count",
    "bytes": "Bytes Bytes.new Bytes.with_capacity Bytes.len Bytes.clear Bytes.view_of Bytes.into_vec "
             "Bytes.to_str Bytes.push_byte Bytes.push_str Bytes.push_bytes each_line find_byte "
             "starts_with ends_with trim_ascii eq parse_u64 parse_i64",
    "num": "min max clamp by_key parse_u64 parse_i64 parse_u8 parse_u32 parse_bool parse_f64",
    "sort": "sort_by_key",
    "json": "encode decode Bad.format Value Value.parse Value.encode Value.get Value.at Value.len "
            "Value.as_bool Value.as_str Value.as_i64 Value.as_u64 Value.as_f64",
    "path": "join file_name parent extension with_extension is_abs normalize relative",
    "mem": "size_of align_of replace swap take",
    "sys": "IoKind IoError Fs.read Fs.read_text Fs.write write_text Fs.exists Fs.list Fs.remove "
           "Fs.make_dir_all MemFs Env.var Env.arg Stdio.read_in Stdio.write_out Stdio.eprintln "
           "Stdio.Capture Clock.now Clock.sleep",
    "rand": "Rng seeded Rng.next Rng.below Rng.unit Rng.range_u64 Rng.range_i64 Rng.shuffle",
}


def _signatures(index: str) -> dict[str, str]:
    lines = {}
    for line in index.splitlines():
        match = re.match(r"^(?:fn|struct|enum|layer|type) (std\.[\w.]+)", line)
        if match:
            lines[match[1]] = line
    sections = {}
    for module, names in SIGNATURES.items():
        heading = f"std.{module}"
        keys = [f"{heading}.{name}" for name in names.split()]
        missing = set(keys) - lines.keys()
        if missing:
            raise ValueError(f"Missing declarations in std.sig: {sorted(missing)}")
        body = "\n".join(lines[key] for key in keys)
        sections[heading] = f"## `{heading}` signatures\n\n```text\n{body}\n```\n\n"
    return sections


def _sections(vendor: Path) -> dict[str, str]:
    def read(name: str) -> str:
        text = (vendor / name).read_text(encoding="utf-8").rstrip("\n")
        if not text.strip():
            raise ValueError(f"Empty manual source: {name}")
        return text

    guide = re.sub(r"(?ms)^##[ \t]+Install[ \t]*$.*?(?=^##[ \t]|\Z)", "", read("SKILL.md"))
    sections = {"SKILL.md": guide.rstrip("\n") + "\n\n"}
    for name in ("language", "traps", "errors"):
        path = f"references/{name}.md"
        sections[path] = read(path) + "\n\n"
    examples = EXAMPLES.copy()
    if (vendor / "examples/kqueue_server.blood").is_file():
        examples["kqueue_server"] = "A nonblocking TCP server"
    for name, title in examples.items():
        path = f"examples/{name}.blood"
        sections[path] = f"## `{name}.blood` — {title}\n\n```blood\n{read(path)}\n```\n\n"
    sections.update(_signatures(read("std.sig")))
    return sections


def build_manual(vendor: Path, tokenizer: Tokenizer, out: Path) -> dict:
    """Measure the exact UTF-8 document, including headers and separators."""
    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    sections = _sections(vendor)
    text = "".join(sections.values())
    tokens = count(text)
    if tokens > MAX_TOKENS and "examples/kqueue_server.blood" in sections:
        del sections["examples/kqueue_server.blood"]
        text = "".join(sections.values())
        tokens = count(text)
    if tokens > MAX_TOKENS:
        raise ValueError(f"Required sections exceed {MAX_TOKENS} Dory tokens: {tokens}")
    hits = check_records_eval_overlap([("teacher_manual", text)], ngram=12)
    if hits:
        raise ValueError(f"Refusing to write teacher manual with held-out overlap: {hits[:3]}")

    data = text.encode("utf-8")
    report = {
        "sections": {name: {"bytes": len(body.encode("utf-8")), "tokens": count(body)}
                     for name, body in sections.items()},
        "total_bytes": len(data),
        "total_tokens": tokens,
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vendor", type=Path, default=Path("vendor/blood"))
    parser.add_argument("--tokenizer", type=Path, default=Path("../dory2/bf16/tokenizer.json"))
    parser.add_argument("--out", type=Path, default=Path("runs/teacher_manual.md"))
    args = parser.parse_args(argv)
    if args.out.resolve().is_relative_to(args.vendor.resolve()) or args.out.resolve() == args.tokenizer.resolve():
        parser.error("--out must be separate from the vendored sources and tokenizer")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    result = build_manual(args.vendor, tokenizer, args.out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
