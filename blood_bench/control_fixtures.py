"""Control fixture schema and four multi-module tasks with held-back tests."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

from .families import task_family_id


@dataclass(frozen=True)
class ControlTask:
    """An offline Python or Rust workspace and a patch to its editable sources."""

    id: str
    language: str
    title: str
    prompt: str
    files: tuple[tuple[str, str], ...]
    protected_files: tuple[str, ...]
    test_command: tuple[str, ...]
    reference_files: tuple[tuple[str, str], ...]
    starter_failure: str
    hidden_tests: str = ""
    family_id: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "family_id", task_family_id(self.id))


def cargo_toml(name: str) -> str:
    return (
        "[package]\n"
        f'name = "{name}"\n'
        'version = "0.1.0"\n'
        'edition = "2021"\n'
    )


_PYTHON_TEST = (sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v")
_RUST_TEST = ("cargo", "test", "--offline")


PYTHON_HARD_TASKS = (
    ControlTask(
        id="ctrl-py-json-patch",
        language="python",
        title="Immutable JSON document patches",
        prompt=(
            "Restore both public APIs for editing parsed JSON trees. tokens(pointer) returns a list of "
            "path components. The empty string denotes the root. Otherwise require a leading slash, "
            "preserve empty keys and decode ~0 as ~ and ~1 as / once. Reject any other escape. "
            "apply(document, operations) returns an independent tree after sequential (op, pointer, value) "
            "triples. Never modify the inputs or share mutable values with them, even on failure. "
            "Use add to insert into an array or create/overwrite a member, replace for existing values, "
            "and remove for existing values (ignore its value). Allow add/replace at the root. "
            "Array indices are canonical unsigned ASCII decimals. Only add permits index len or '-' "
            "for append. Every parent must already exist. Raise ValueError for invalid pointers, paths "
            "or operations, including root removal. Use only the standard library."
        ),
        files=(
            ("pointer.py", '''def tokens(pointer: str) -> list[str]:
    if not pointer:
        return []
    return [part.replace("~0", "~").replace("~1", "/")
            for part in pointer.strip("/").split("/")]
'''),
            ("patch.py", '''from pointer import tokens


def apply(document, operations):
    result = document.copy()
    for op, pointer, value in operations:
        path = tokens(pointer)
        parent = result
        for part in path[:-1]:
            parent = parent[int(part) if isinstance(parent, list) else part]
        key = int(path[-1]) if isinstance(parent, list) else path[-1]
        if op == "remove":
            del parent[key]
        else:
            parent[key] = value
    return result
'''),
            ("tests/test_patch.py", '''import unittest
from patch import apply
from pointer import tokens


class DocumentTests(unittest.TestCase):
    def test_address(self):
        self.assertEqual(tokens("/a~1b/~01/"), ["a/b", "~1", ""])

    def test_insert(self):
        doc = {"a/b": [1, 2]}
        self.assertEqual(apply(doc, [("add", "/a~1b/1", 8)]), {"a/b": [1, 8, 2]})
        self.assertEqual(doc, {"a/b": [1, 2]})
'''),
        ),
        protected_files=("tests/test_patch.py",),
        test_command=_PYTHON_TEST,
        starter_failure="FAIL: test_insert",
        reference_files=(
            ("pointer.py", '''import re


def tokens(pointer: str) -> list[str]:
    if pointer == "":
        return []
    if not pointer.startswith("/") or re.search(r"~(?![01])", pointer):
        raise ValueError(pointer)
    return [part.replace("~1", "/").replace("~0", "~") for part in pointer[1:].split("/")]
'''),
            ("patch.py", '''from copy import deepcopy
import re
from pointer import tokens


def key_for(parent, token, adding=False):
    if isinstance(parent, dict):
        if adding or token in parent:
            return token
    elif isinstance(parent, list):
        if adding and token == "-":
            return len(parent)
        if re.fullmatch(r"0|[1-9][0-9]*", token):
            index = int(token)
            if index < len(parent) or (adding and index == len(parent)):
                return index
    raise ValueError(token)


def apply(document, operations):
    result = deepcopy(document)
    for op, pointer, value in operations:
        if op not in ("add", "replace", "remove"):
            raise ValueError(op)
        parts = tokens(pointer)
        if not parts:
            if op == "remove":
                raise ValueError(pointer)
            result = deepcopy(value)
            continue
        parent = result
        for token in parts[:-1]:
            parent = parent[key_for(parent, token)]
        key = key_for(parent, parts[-1], op == "add")
        if op == "remove":
            del parent[key]
        elif op == "add" and isinstance(parent, list):
            parent.insert(key, deepcopy(value))
        else:
            parent[key] = deepcopy(value)
    return result
'''),
        ),
        hidden_tests='''import unittest
from pointer import tokens
from patch import apply


class PatchChecks(unittest.TestCase):
    def test_nested_and_root(self):
        value = {"": {"~1": [7]}}
        out = apply(None, [("replace", "", value), ("add", "//~01/-", 5),
                           ("remove", "//~01/0", None), ("add", "//~01/1", 9)])
        self.assertEqual(out, {"": {"~1": [5, 9]}})
        self.assertEqual(value, {"": {"~1": [7]}})
        self.assertEqual(apply({}, [("add", "", 3)]), 3)
        self.assertEqual(
            apply([{"a": 0}], [("replace", "/0/a", 1), ("add", "/0/k", 2), ("replace", "/0/k", 3)]),
            [{"a": 1, "k": 3}],
        )
        self.assertEqual(apply({"k": 2}, [("add", "/k", [1])]), {"k": [1]})

    def test_aliases_and_rejections(self):
        doc = {"items": [1]}
        value = []
        result = apply(doc, [("add", "/01", value), ("add", "/-", 4)])
        self.assertEqual(result, {"items": [1], "01": [], "-": 4})
        result["items"].clear()
        result["01"].append(2)
        self.assertEqual(doc, {"items": [1]})
        self.assertEqual(value, [])
        for path in ("items", "/a~", "/x~2y", "/~0~x"):
            with self.assertRaises(ValueError):
                tokens(path)
        for op, path in (("remove", ""), ("replace", "/missing"), ("add", "/no/child"),
                         ("move", "/items"), ("add", "/items/02"), ("replace", "/items/-"),
                         ("remove", "/items/-1"), ("add", "/items/3"), ("add", "/items/٠")):
            with self.assertRaises(ValueError):
                apply(doc, [("add", "/items/0", 2), (op, path, 1)])
            self.assertEqual(doc, {"items": [1]})
''',
    ),
    ControlTask(
        id="ctrl-py-media-negotiation",
        language="python",
        title="Media representation negotiation",
        prompt=(
            "Repair parse_accept and choose using the existing public signatures. Parse an ordered "
            "comma-separated list of type/subtype ranges, also allowing type/* and */*. Concrete parts "
            "contain ASCII letters, digits, '+', '-' or '.'. Ignore case and surrounding whitespace "
            "on fields separated by commas, semicolons and equals. Each range permits just one optional "
            "q parameter, 0 or 1 with an optional 1–3 digit decimal fraction, at most 1. Return lowercase "
            "(type, subtype, integer quality in thousandths) triples, default 1000. A blank header means "
            "accept everything. Reject malformed headers with ValueError. For each valid concrete offer, "
            "use its most specific matching range (first listed among ties). Exclude unmatched and "
            "zero-quality offers. Return the original offer with greatest quality, then greatest specificity, "
            "then earliest server order, or None if none qualify. Use only the standard library."
        ),
        files=(
            ("accept.py", '''def parse_accept(header: str) -> list[tuple[str, str, int]]:
    rows = []
    for field in header.split(","):
        name, sep, param = field.strip().partition(";")
        major, minor = name.split("/")
        q = int(float(param.split("=")[1]) * 1000) if sep else 1000
        rows.append((major, minor, q))
    return rows
'''),
            ("select_media.py", '''from accept import parse_accept


def choose(header: str, offers: list[str]) -> str | None:
    ranges = parse_accept(header)
    best = None
    quality = 0
    for offer in offers:
        major, minor = offer.split("/")
        for a, b, q in ranges:
            if a in ("*", major) and b in ("*", minor) and q > quality:
                quality = q
                best = offer
    return best
'''),
            ("tests/test_media.py", '''import unittest
from accept import parse_accept
from select_media import choose


class MediaTests(unittest.TestCase):
    def test_weights(self):
        self.assertEqual(parse_accept("TEXT/*;q=0.8, image/png"),
                         [("text", "*", 800), ("image", "png", 1000)])

    def test_preference(self):
        offers = ["text/plain", "image/png"]
        self.assertEqual(choose("*/*, text/plain;q=0", offers), "image/png")
'''),
        ),
        protected_files=("tests/test_media.py",),
        test_command=_PYTHON_TEST,
        starter_failure="FAIL: test_preference",
        reference_files=(
            ("accept.py", r'''import re


def parse_accept(header: str) -> list[tuple[str, str, int]]:
    if not header.strip():
        return [("*", "*", 1000)]
    rows = []
    for field in header.split(","):
        match = re.fullmatch(
            r"([a-z0-9+.-]+|\*)/([a-z0-9+.-]+|\*)(?:\s*;\s*q\s*=\s*([01])(?:\.([0-9]{1,3}))?)?",
            field.strip(), re.I | re.ASCII,
        )
        if not match:
            raise ValueError(field)
        major, minor, whole, fraction = match.groups()
        quality = int(whole or "1") * 1000 + int((fraction or "").ljust(3, "0"))
        if quality > 1000 or (major == "*" and minor != "*"):
            raise ValueError(field)
        rows.append((major.lower(), minor.lower(), quality))
    return rows
'''),
            ("select_media.py", '''from accept import parse_accept


def choose(header: str, offers: list[str]) -> str | None:
    ranges = parse_accept(header)
    best = None
    rank = (0, -1)
    for offer in offers:
        major, minor = offer.lower().split("/")
        specificity = -1
        quality = 0
        for a, b, q in ranges:
            if a in ("*", major) and b in ("*", minor):
                score = (a != "*") + (b != "*")
                if score > specificity:
                    specificity, quality = score, q
        if quality and (quality, specificity) > rank:
            best, rank = offer, (quality, specificity)
    return best
'''),
        ),
        hidden_tests='''import unittest
from accept import parse_accept
from select_media import choose


class PreferenceChecks(unittest.TestCase):
    def test_order_and_case(self):
        offers = ["Image/PNG", "Text/Plain", "Text/Html"]
        self.assertEqual(choose(" */* ; Q = 0.90, TEXT/*;q=0.9", offers), "Text/Plain")
        self.assertEqual(choose("text/html,text/plain", offers), "Text/Plain")
        self.assertEqual(choose("text/*;q=0.9, image/png;q=0.6", offers), "Text/Plain")
        self.assertEqual(choose("image/*;q=0.3, text/*;q=0.9, text/plain;q=0.2", offers), "Text/Html")
        self.assertEqual(choose("text/*;q=0, */*;q=0.001", offers), "Image/PNG")
        self.assertIsNone(choose("text/*;q=0, text/*", offers))
        self.assertIsNone(choose("application/zip", offers))
        self.assertEqual(choose("", offers), "Image/PNG")
        self.assertEqual(parse_accept("Application/ld+JSON;q=0.023"), [("application", "ld+json", 23)])

    def test_rejected_header(self):
        for item in ("*/xml", "text", "text/", "x/y,", "x/y;p=1", "x/y;q=.5",
                     "x/y;q=0.1234", "x/y;q=1.001", "x/y;q=0;q=1", "☃/x", "x/y;q=-1"):
            with self.assertRaises(ValueError):
                choose(item, [])
''',
    ),
)


RUST_HARD_TASKS = (
    ControlTask(
        id="ctrl-rs-admissions",
        language="rust",
        title="School admissions with incomplete preferences",
        prompt=(
            "Fix offer and match_students. Students and schools have zero-based IDs. Preference rows "
            "list distinct valid IDs, best first. Each school has a ranking and a seat count. "
            "offer receives a school's valid, sorted roster and a new applicant. Keep up to seats "
            "of the best students in ranking order. An unlisted applicant is unacceptable. Return "
            "Some(id) for a rejected or displaced student, otherwise None. Students initially apply in "
            "ID order to their first choice. Rejected and displaced students go to the back of the queue "
            "and next try their highest untried choice. Stop when no more proposals are possible. "
            "Return each student's final school, or None if unmatched. Use only the standard library."
        ),
        files=(
            ("Cargo.toml", cargo_toml("admissions")),
            ("src/lib.rs", "pub mod rank;\npub mod assign;\n"),
            ("src/rank.rs", '''pub fn offer(holders: &mut Vec<usize>, candidate: usize, ranking: &[usize], seats: usize)
    -> Option<usize>
{
    if holders.len() >= seats || !ranking.contains(&candidate) {
        return Some(candidate);
    }
    holders.push(candidate);
    None
}
'''),
            ("src/assign.rs", '''use crate::rank::offer;

pub fn match_students(preferences: &[Vec<usize>], rankings: &[Vec<usize>], seats: &[usize])
    -> Vec<Option<usize>>
{
    let mut holders = vec![Vec::new(); rankings.len()];
    let mut assigned = vec![None; preferences.len()];
    for (id, choices) in preferences.iter().enumerate() {
        if let Some(&school) = choices.first() {
            if offer(&mut holders[school], id, &rankings[school], seats[school]).is_none() {
                assigned[id] = Some(school);
            }
        }
    }
    assigned
}
'''),
            ("tests/integration.rs", '''use admissions::{rank::offer, assign::match_students};

#[test]
fn seat_changes_hands() {
    let mut roster = vec![0];
    assert_eq!(offer(&mut roster, 1, &[1, 0], 1), Some(0));
    assert_eq!(roster, vec![1]);
}

#[test]
fn reassign() {
    let prefs = [vec![0, 1], vec![0, 1]];
    let ranks = [vec![1, 0], vec![0]];
    assert_eq!(match_students(&prefs, &ranks, &[1, 1]), vec![Some(1), Some(0)]);
}
'''),
        ),
        protected_files=("Cargo.toml", "src/lib.rs", "tests/integration.rs"),
        test_command=_RUST_TEST,
        starter_failure="test reassign ... FAILED",
        reference_files=(
            ("src/rank.rs", '''pub fn offer(holders: &mut Vec<usize>, candidate: usize, ranking: &[usize], seats: usize)
    -> Option<usize>
{
    if !ranking.contains(&candidate) {
        return Some(candidate);
    }
    holders.push(candidate);
    holders.sort_by_key(|id| ranking.iter().position(|s| s == id));
    if holders.len() > seats { holders.pop() } else { None }
}
'''),
            ("src/assign.rs", '''use crate::rank::offer;
use std::collections::VecDeque;

pub fn match_students(preferences: &[Vec<usize>], rankings: &[Vec<usize>], seats: &[usize])
    -> Vec<Option<usize>>
{
    let mut holders = vec![Vec::new(); rankings.len()];
    let mut next = vec![0; preferences.len()];
    let mut waiting: VecDeque<_> = (0..preferences.len()).collect();
    while let Some(id) = waiting.pop_front() {
        if let Some(&school) = preferences[id].get(next[id]) {
            next[id] += 1;
            if let Some(loser) = offer(&mut holders[school], id, &rankings[school], seats[school]) {
                waiting.push_back(loser);
            }
        }
    }
    let mut assigned = vec![None; preferences.len()];
    for (school, roster) in holders.iter().enumerate() {
        for &id in roster {
            assigned[id] = Some(school);
        }
    }
    assigned
}
'''),
        ),
        hidden_tests='''use admissions::{rank::offer, assign::match_students};

#[test]
fn limited_roster() {
    let mut roster = vec![1];
    let ranks = [0, 3, 1, 4];
    assert_eq!(offer(&mut roster, 2, &ranks, 2), Some(2));
    assert_eq!(offer(&mut roster, 3, &ranks, 2), None);
    assert_eq!(roster, vec![3, 1]);
    assert_eq!(offer(&mut roster, 4, &ranks, 2), Some(4));
    assert_eq!(offer(&mut roster, 0, &ranks, 2), Some(1));
    assert_eq!(roster, vec![0, 3]);
    assert_eq!(offer(&mut vec![], 1, &ranks, 0), Some(1));
}

#[test]
fn cascade() {
    let prefs = [vec![0, 1, 2], vec![1, 0, 2], vec![0], vec![2], vec![]];
    let ranks = [vec![2, 0, 1], vec![0, 1], vec![1, 3]];
    assert_eq!(match_students(&prefs, &ranks, &[1, 1, 2]),
               vec![Some(1), Some(2), Some(0), Some(2), None]);
    assert_eq!(match_students(&prefs, &ranks, &[0, 0, 1]),
               vec![None, Some(2), None, None, None]);
    assert_eq!(match_students(&[vec![0], vec![0]], &[vec![1]], &[2]),
               vec![None, Some(0)]);
    assert!(match_students(&[], &[], &[]).is_empty());
}
''',
    ),
    ControlTask(
        id="ctrl-rs-text-diff",
        language="rust",
        title="Apply line-oriented text changes",
        prompt=(
            "Restore parse and apply. Input lines have no line endings. A diff consists of zero or "
            "more hunks. Each header is exactly '@@ -a,b +c,d @@' with unsigned ASCII decimal usize "
            "fields. Return (old offset, old count, new offset, new count) using zero-based offsets. "
            "Each start is one-based if its count is positive. For zero count the start is the number "
            "of lines preceding the empty range, possibly zero. Hunk body lines have one prefix: space "
            "copies a matching source line, '-' deletes a matching source line, '+' inserts the payload. "
            "Copy gaps and trailing source lines unchanged. Validate counts, source bounds, exact text, "
            "ordered non-overlapping source ranges and resulting output offsets. Return Err(\"header\") "
            "for malformed headers, Err(\"patch\") for invalid hunk contents or placement. Use only std."
        ),
        files=(
            ("Cargo.toml", cargo_toml("text_diff")),
            ("src/lib.rs", "pub mod header;\npub mod patch;\n"),
            ("src/header.rs", '''pub fn parse(line: &str) -> Result<(usize, usize, usize, usize), &'static str> {
    let mut nums = line.split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty()).filter_map(|s| s.parse::<usize>().ok());
    let a = nums.next().ok_or("header")?;
    let b = nums.next().ok_or("header")?;
    let c = nums.next().ok_or("header")?;
    let d = nums.next().ok_or("header")?;
    Ok((a.saturating_sub(1), b, c.saturating_sub(1), d))
}
'''),
            ("src/patch.rs", '''use crate::header::parse;

pub fn apply(source: &[&str], lines: &[&str]) -> Result<Vec<String>, &'static str> {
    let mut out: Vec<String> = source.iter().map(|s| s.to_string()).collect();
    if let Some(line) = lines.first() {
        let (_, _, mut pos, _) = parse(line)?;
        for body in &lines[1..] {
            if let Some(text) = body.strip_prefix('+') {
                if pos > out.len() { return Err("patch"); }
                out.insert(pos, text.to_owned());
                pos += 1;
            } else if body.starts_with('-') && pos < out.len() {
                out.remove(pos);
            }
        }
    }
    Ok(out)
}
'''),
            ("tests/integration.rs", '''use text_diff::{header::parse, patch::apply};

#[test]
fn insert_between_lines() {
    assert_eq!(parse("@@ -2,0 +3,1 @@"), Ok((2, 0, 2, 1)));
    assert_eq!(apply(&["a", "b", "c"], &["@@ -2,0 +3,1 @@", "+x"]).unwrap(),
               ["a", "b", "x", "c"]);
}

#[test]
fn wrong_source() {
    assert_eq!(apply(&["a"], &["@@ -1,1 +0,0 @@", "-b"]), Err("patch"));
}
'''),
        ),
        protected_files=("Cargo.toml", "src/lib.rs", "tests/integration.rs"),
        test_command=_RUST_TEST,
        starter_failure="test wrong_source ... FAILED",
        reference_files=(
            ("src/header.rs", '''fn range(text: &str) -> Option<(usize, usize)> {
    let (start, count) = text.split_once(',')?;
    if !start.bytes().chain(count.bytes()).all(|c| c.is_ascii_digit()) { return None; }
    let start = start.parse::<usize>().ok()?;
    let count = count.parse::<usize>().ok()?;
    Some((if count == 0 { start } else { start.checked_sub(1)? }, count))
}

pub fn parse(line: &str) -> Result<(usize, usize, usize, usize), &'static str> {
    let inner = line.strip_prefix("@@ -").and_then(|s| s.strip_suffix(" @@")).ok_or("header")?;
    let (old, new) = inner.split_once(" +").ok_or("header")?;
    let (a, b) = range(old).ok_or("header")?;
    let (c, d) = range(new).ok_or("header")?;
    Ok((a, b, c, d))
}
'''),
            ("src/patch.rs", '''use crate::header::parse;

pub fn apply(source: &[&str], lines: &[&str]) -> Result<Vec<String>, &'static str> {
    let mut out = Vec::new();
    let mut cursor = 0;
    let mut diff = lines.iter().copied().peekable();
    while let Some(header) = diff.next() {
        let (old, removed, new, added) = parse(header)?;
        let gap = source.get(cursor..old).ok_or("patch")?;
        out.extend(gap.iter().map(|s| s.to_string()));
        if out.len() != new { return Err("patch"); }
        cursor = old;
        while let Some(line) = diff.next_if(|s| !s.starts_with("@@")) {
            if let Some(text) = line.strip_prefix('+') {
                out.push(text.to_owned());
            } else {
                let text = line.strip_prefix(' ').or_else(|| line.strip_prefix('-')).ok_or("patch")?;
                if source.get(cursor) != Some(&text) { return Err("patch"); }
                cursor += 1;
                if line.starts_with(' ') { out.push(text.to_owned()); }
            }
        }
        if cursor - old != removed || out.len() - new != added { return Err("patch"); }
    }
    out.extend(source[cursor..].iter().map(|s| s.to_string()));
    Ok(out)
}
'''),
        ),
        hidden_tests='''use text_diff::{header::parse, patch::apply};

#[test]
fn shifted_hunks() {
    let src = ["🎯", "", "b", "c", "d"];
    let diff = ["@@ -1,2 +1,3 @@", " 🎯", "-", "+a", "+", "@@ -4,1 +4,0 @@", "-c",
                "@@ -5,0 +6,1 @@", "+tail"];
    assert_eq!(apply(&src, &diff).unwrap(), ["🎯", "a", "", "b", "d", "tail"]);
    assert_eq!(apply(&[], &["@@ -0,0 +1,1 @@", "+初"]).unwrap(), ["初"]);
    assert_eq!(apply(&src, &[]).unwrap(), src);
}

#[test]
fn inconsistent_diff() {
    for text in ["@@ -0,1 +1,1 @@", "@@ -1,1 +0,1 @@", "@@ -1 +1 @@", "@@ -1,1 +1,1 @@ ",
                 "@@ -+1,1 +1,1 @@", "@@ -1,1 +1,184467440737095516160 @@"] {
        assert_eq!(parse(text), Err("header"));
        assert_eq!(apply(&["x"], &[text]), Err("header"));
    }
    for diff in [
        vec!["@@ -1,1 +1,1 @@", " z"],
        vec!["@@ -1,2 +1,1 @@", " x"],
        vec!["@@ -1,1 +1,2 @@", " x"],
        vec!["@@ -1,1 +2,1 @@", " x"],
        vec!["@@ -1,1 +2,1 @@", " x", "+y"],
        vec!["@@ -2,0 +3,1 @@", "+z"],
        vec!["@@ -1,1 +1,1 @@", " x", "@@ -1,1 +2,1 @@", " x"],
        vec!["@@ -1,1 +1,1 @@", "?x"],
    ] {
        assert_eq!(apply(&["x"], &diff), Err("patch"));
    }
}
''',
    ),
)
