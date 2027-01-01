"""Non-Blood Rust and Python tasks for the OpenCode control condition.

Each project has protected tests. Seven multi-module projects also have
held-back checks that run only in an independent grading workspace.
"""

from __future__ import annotations

import copy
import json
import re
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from .control_fixtures import (
    PYTHON_HARD_TASKS,
    RUST_HARD_TASKS,
    ControlTask,
    cargo_toml as _cargo_toml,
)
from .control_replacements import RUST_REPLACEMENTS
from .opencode import (
    OPENCODE_TOOLS,
    ModelTurn,
    OpenCodeWorkspace,
    _estimate_messages_tokens,
)
from .runner import run_cmd
from .schema import (
    AttemptRecord,
    GradeResult,
    HarnessMode,
    TaskRun,
    ToolCallRecord,
)

# Control tasks omit the Blood-specific `skill` tool so the palette matches standard OpenCode.
CONTROL_OPENCODE_TOOLS: list[dict[str, Any]] = [
    copy.deepcopy(t) for t in OPENCODE_TOOLS if t["function"]["name"] != "skill"
]
# The general-purpose palette must not teach the target language through
# examples in the schema descriptions.
for _tool in CONTROL_OPENCODE_TOOLS:
    _fn = _tool["function"]
    if _fn["name"] == "shell":
        _fn["description"] = "Run a command inside the workspace."
    elif _fn["name"] == "glob":
        _fn["description"] = "List workspace files matching a glob pattern."
        _fn["parameters"]["properties"]["pattern"]["description"] = "Glob relative to the workspace root."


_PYTHON_BASE_TASKS: tuple[ControlTask, ...] = (
    ControlTask(
        id="ctrl-py-lru-cache",
        starter_failure="FAIL: test_get_promotes_recency",
        language="python",
        title="Bounded LRU Cache (recency + overwrite + peek)",
        prompt=(
            "Fix the bugs in `cache.py` and `eviction.py` so all unit tests pass:\n"
            "1. `LRUCache.get(key)` must mark `key` as most-recently-used.\n"
            "2. `LRUCache.put(key, value)` updating an existing key at full capacity must NOT evict another key, "
            "and must refresh `key`'s recency.\n"
            "3. Implement `LRUCache.peek(key, default=None)` that returns the value WITHOUT changing recency.\n"
            "Run `python3 -m unittest discover -s tests -v` via `shell` to verify."
        ),
        files=(
            (
                "eviction.py",
                "from collections import OrderedDict\n\n"
                "class RecencyTracker:\n"
                "    def __init__(self) -> None:\n"
                "        self._order: OrderedDict[str, None] = OrderedDict()\n\n"
                "    def touch(self, key: str) -> None:\n"
                "        self._order[key] = None\n\n"
                "    def evict_lru(self) -> str:\n"
                "        key, _ = self._order.popitem(last=False)\n"
                "        return key\n\n"
                "    def remove(self, key: str) -> None:\n"
                "        self._order.pop(key, None)\n\n"
                "    def __len__(self) -> int:\n"
                "        return len(self._order)\n",
            ),
            (
                "cache.py",
                "from eviction import RecencyTracker\n\n"
                "class LRUCache:\n"
                "    def __init__(self, capacity: int) -> None:\n"
                "        if capacity <= 0:\n"
                "            raise ValueError('capacity must be positive')\n"
                "        self.capacity = capacity\n"
                "        self._store: dict[str, object] = {}\n"
                "        self._tracker = RecencyTracker()\n\n"
                "    def get(self, key: str, default: object = None) -> object:\n"
                "        if key not in self._store:\n"
                "            return default\n"
                "        return self._store[key]\n\n"
                "    def put(self, key: str, value: object) -> None:\n"
                "        if len(self._store) >= self.capacity:\n"
                "            victim = self._tracker.evict_lru()\n"
                "            self._store.pop(victim, None)\n"
                "        self._store[key] = value\n"
                "        self._tracker.touch(key)\n",
            ),
            (
                "tests/test_cache.py",
                "import unittest\n"
                "from cache import LRUCache\n\n"
                "class TestLRUCache(unittest.TestCase):\n"
                "    def test_get_promotes_recency(self):\n"
                "        c = LRUCache(2)\n"
                "        c.put('a', 1)\n"
                "        c.put('b', 2)\n"
                "        self.assertEqual(c.get('a'), 1)\n"
                "        c.put('c', 3)\n"
                "        self.assertIsNone(c.get('b'))\n"
                "        self.assertEqual(c.get('a'), 1)\n"
                "        self.assertEqual(c.get('c'), 3)\n\n"
                "    def test_overwrite_does_not_evict(self):\n"
                "        c = LRUCache(2)\n"
                "        c.put('a', 1)\n"
                "        c.put('b', 2)\n"
                "        c.put('a', 10)\n"
                "        self.assertEqual(c.get('b'), 2)\n"
                "        self.assertEqual(c.get('a'), 10)\n"
                "        c.put('c', 3)\n"
                "        self.assertIsNone(c.get('b'))\n"
                "        self.assertEqual(c.get('a'), 10)\n\n"
                "    def test_update_most_recent_keeps_other_resident(self):\n"
                "        c = LRUCache(2)\n"
                "        c.put('a', 1)\n"
                "        c.put('b', 2)\n"
                "        c.put('b', 3)\n"
                "        self.assertEqual(c.get('a'), 1)\n\n"
                "    def test_capacity_one_overwrite(self):\n"
                "        c = LRUCache(1)\n"
                "        c.put('x', 1)\n"
                "        c.put('x', 2)\n"
                "        self.assertEqual(c.get('x'), 2)\n\n"
                "    def test_peek_preserves_recency(self):\n"
                "        c = LRUCache(2)\n"
                "        c.put('a', 1)\n"
                "        c.put('b', 2)\n"
                "        self.assertEqual(c.peek('a'), 1)\n"
                "        self.assertEqual(c.peek('missing', -1), -1)\n"
                "        c.put('c', 3)\n"
                "        self.assertIsNone(c.get('a'))\n"
                "        self.assertEqual(c.get('b'), 2)\n",
            ),
        ),
        protected_files=("tests/test_cache.py",),
        test_command=(sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"),
        reference_files=(
            (
                "eviction.py",
                "from collections import OrderedDict\n\n"
                "class RecencyTracker:\n"
                "    def __init__(self) -> None:\n"
                "        self._order: OrderedDict[str, None] = OrderedDict()\n\n"
                "    def touch(self, key: str) -> None:\n"
                "        if key in self._order:\n"
                "            self._order.move_to_end(key)\n"
                "        else:\n"
                "            self._order[key] = None\n\n"
                "    def evict_lru(self) -> str:\n"
                "        key, _ = self._order.popitem(last=False)\n"
                "        return key\n\n"
                "    def remove(self, key: str) -> None:\n"
                "        self._order.pop(key, None)\n\n"
                "    def __len__(self) -> int:\n"
                "        return len(self._order)\n",
            ),
            (
                "cache.py",
                "from eviction import RecencyTracker\n\n"
                "class LRUCache:\n"
                "    def __init__(self, capacity: int) -> None:\n"
                "        if capacity <= 0:\n"
                "            raise ValueError('capacity must be positive')\n"
                "        self.capacity = capacity\n"
                "        self._store: dict[str, object] = {}\n"
                "        self._tracker = RecencyTracker()\n\n"
                "    def get(self, key: str, default: object = None) -> object:\n"
                "        if key not in self._store:\n"
                "            return default\n"
                "        self._tracker.touch(key)\n"
                "        return self._store[key]\n\n"
                "    def peek(self, key: str, default: object = None) -> object:\n"
                "        return self._store.get(key, default)\n\n"
                "    def put(self, key: str, value: object) -> None:\n"
                "        if key not in self._store and len(self._store) >= self.capacity:\n"
                "            victim = self._tracker.evict_lru()\n"
                "            self._store.pop(victim, None)\n"
                "        self._store[key] = value\n"
                "        self._tracker.touch(key)\n",
            ),
        ),
    ),
    ControlTask(
        id="ctrl-py-semver-range",
        starter_failure="FAIL: test_caret_major_and_zero",
        language="python",
        title="SemVer Caret & Tilde Range Matcher",
        prompt=(
            "Fix `semver.py` and `matcher.py` so all tests pass:\n"
            "1. Prerelease versions (e.g. `1.0.0-alpha.1`) must sort BEFORE the corresponding release (`1.0.0`), "
            "and numeric prerelease identifiers compare numerically (`alpha.2 < alpha.10`).\n"
            "2. Caret ranges (`^`): `^1.2.3` means `>=1.2.3, <2.0.0`; `^0.2.3` means `>=0.2.3, <0.3.0`; "
            "`^0.0.3` means `>=0.0.3, <0.0.4`.\n"
            "3. Tilde ranges (`~`): `~1.2.3` means `>=1.2.3, <1.3.0`.\n"
            "Run `python3 -m unittest discover -s tests -v` via `shell` to verify."
        ),
        files=(
            (
                "semver.py",
                "from dataclasses import dataclass\n\n"
                "@dataclass(frozen=True)\n"
                "class SemVer:\n"
                "    major: int\n"
                "    minor: int\n"
                "    patch: int\n"
                "    prerelease: tuple[str, ...] = ()\n\n"
                "    @classmethod\n"
                "    def parse(cls, raw: str) -> 'SemVer':\n"
                "        core, _, pre = raw.strip().partition('-')\n"
                "        parts = core.split('.')\n"
                "        if len(parts) != 3:\n"
                "            raise ValueError(f'invalid semver: {raw}')\n"
                "        pre_tuple = tuple(pre.split('.')) if pre else ()\n"
                "        return cls(int(parts[0]), int(parts[1]), int(parts[2]), pre_tuple)\n\n"
                "    def _key(self) -> tuple:\n"
                "        return (self.major, self.minor, self.patch, self.prerelease)\n\n"
                "    def __lt__(self, other: 'SemVer') -> bool:\n"
                "        return self._key() < other._key()\n\n"
                "    def __le__(self, other: 'SemVer') -> bool:\n"
                "        return self._key() <= other._key()\n",
            ),
            (
                "matcher.py",
                "from semver import SemVer\n\n"
                "def satisfies(version_str: str, expr: str) -> bool:\n"
                "    v = SemVer.parse(version_str)\n"
                "    expr = expr.strip()\n"
                "    if expr.startswith('^'):\n"
                "        lo = SemVer.parse(expr[1:])\n"
                "        hi = SemVer(lo.major + 1, 0, 0)\n"
                "        return lo <= v < hi\n"
                "    if expr.startswith('~'):\n"
                "        lo = SemVer.parse(expr[1:])\n"
                "        hi = SemVer(lo.major, lo.minor, lo.patch + 1)\n"
                "        return lo <= v < hi\n"
                "    return v == SemVer.parse(expr)\n",
            ),
            (
                "tests/test_semver.py",
                "import unittest\n"
                "from semver import SemVer\n"
                "from matcher import satisfies\n\n"
                "class TestSemVer(unittest.TestCase):\n"
                "    def test_prerelease_order(self):\n"
                "        self.assertLess(SemVer.parse('1.0.0-alpha.1'), SemVer.parse('1.0.0'))\n"
                "        self.assertLess(SemVer.parse('1.0.0-alpha.2'), SemVer.parse('1.0.0-alpha.10'))\n"
                "        self.assertLess(SemVer.parse('1.0.0-alpha'), SemVer.parse('1.0.0-alpha.1'))\n\n"
                "    def test_caret_major_and_zero(self):\n"
                "        self.assertFalse(satisfies('1.2.2', '^1.2.3'))\n"
                "        self.assertTrue(satisfies('1.9.0', '^1.2.3'))\n"
                "        self.assertFalse(satisfies('2.0.0', '^1.2.3'))\n"
                "        self.assertTrue(satisfies('0.2.9', '^0.2.3'))\n"
                "        self.assertFalse(satisfies('0.3.0', '^0.2.3'))\n"
                "        self.assertTrue(satisfies('0.0.3', '^0.0.3'))\n"
                "        self.assertFalse(satisfies('0.0.4', '^0.0.3'))\n\n"
                "    def test_tilde(self):\n"
                "        self.assertTrue(satisfies('1.2.9', '~1.2.3'))\n"
                "        self.assertFalse(satisfies('1.3.0', '~1.2.3'))\n"
                "        self.assertFalse(satisfies('1.2.2', '~1.2.3'))\n",
            ),
        ),
        protected_files=("tests/test_semver.py",),
        test_command=(sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"),
        reference_files=(
            (
                "semver.py",
                "from dataclasses import dataclass\n\n"
                "@dataclass(frozen=True)\n"
                "class SemVer:\n"
                "    major: int\n"
                "    minor: int\n"
                "    patch: int\n"
                "    prerelease: tuple[str, ...] = ()\n\n"
                "    @classmethod\n"
                "    def parse(cls, raw: str) -> 'SemVer':\n"
                "        core, _, pre = raw.strip().partition('-')\n"
                "        parts = core.split('.')\n"
                "        if len(parts) != 3:\n"
                "            raise ValueError(f'invalid semver: {raw}')\n"
                "        pre_tuple = tuple(pre.split('.')) if pre else ()\n"
                "        return cls(int(parts[0]), int(parts[1]), int(parts[2]), pre_tuple)\n\n"
                "    def _key(self) -> tuple:\n"
                "        is_release = 1 if not self.prerelease else 0\n"
                "        pre_key = tuple(\n"
                "            (0, int(p)) if p.isdigit() else (1, p) for p in self.prerelease\n"
                "        )\n"
                "        return (self.major, self.minor, self.patch, is_release, pre_key)\n\n"
                "    def __lt__(self, other: 'SemVer') -> bool:\n"
                "        return self._key() < other._key()\n\n"
                "    def __le__(self, other: 'SemVer') -> bool:\n"
                "        return self._key() <= other._key()\n",
            ),
            (
                "matcher.py",
                "from semver import SemVer\n\n"
                "def satisfies(version_str: str, expr: str) -> bool:\n"
                "    v = SemVer.parse(version_str)\n"
                "    expr = expr.strip()\n"
                "    if expr.startswith('^'):\n"
                "        lo = SemVer.parse(expr[1:])\n"
                "        if lo.major > 0:\n"
                "            hi = SemVer(lo.major + 1, 0, 0)\n"
                "        elif lo.minor > 0:\n"
                "            hi = SemVer(0, lo.minor + 1, 0)\n"
                "        else:\n"
                "            hi = SemVer(0, 0, lo.patch + 1)\n"
                "        return lo <= v < hi\n"
                "    if expr.startswith('~'):\n"
                "        lo = SemVer.parse(expr[1:])\n"
                "        hi = SemVer(lo.major, lo.minor + 1, 0)\n"
                "        return lo <= v < hi\n"
                "    return v == SemVer.parse(expr)\n",
            ),
        ),
    ),
    ControlTask(
        id="ctrl-py-interval-merge",
        starter_failure="FAIL: test_merge_touching_and_empty",
        language="python",
        title="Half-Open Interval Merge & Subtraction",
        prompt=(
            "Fix `intervals.py` and `calendar_ops.py` for half-open `[start, end)` integer intervals:\n"
            "1. `merge_intervals` must merge both overlapping AND touching intervals (e.g. `(1, 3)` and `(3, 5)` -> `(1, 5)`) "
            "and drop empty intervals where `start >= end`.\n"
            "2. `subtract_intervals(base, busy)` must subtract all busy intervals from merged base intervals, "
            "splitting any base interval that strictly encloses a busy interval into two pieces.\n"
            "Run `python3 -m unittest discover -s tests -v` via `shell` to verify."
        ),
        files=(
            (
                "intervals.py",
                "def merge_intervals(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
                "    if not spans:\n"
                "        return []\n"
                "    ordered = sorted(spans)\n"
                "    out = [ordered[0]]\n"
                "    for start, end in ordered[1:]:\n"
                "        prev_s, prev_e = out[-1]\n"
                "        if start < prev_e:\n"
                "            out[-1] = (prev_s, max(prev_e, end))\n"
                "        else:\n"
                "            out.append((start, end))\n"
                "    return out\n",
            ),
            (
                "calendar_ops.py",
                "from intervals import merge_intervals\n\n"
                "def subtract_intervals(\n"
                "    base: list[tuple[int, int]],\n"
                "    busy: list[tuple[int, int]],\n"
                ") -> list[tuple[int, int]]:\n"
                "    free = merge_intervals(base)\n"
                "    for b_start, b_end in merge_intervals(busy):\n"
                "        next_free: list[tuple[int, int]] = []\n"
                "        for f_start, f_end in free:\n"
                "            if b_end <= f_start or b_start >= f_end:\n"
                "                next_free.append((f_start, f_end))\n"
                "            elif b_start > f_start:\n"
                "                next_free.append((f_start, b_start))\n"
                "            elif b_end < f_end:\n"
                "                next_free.append((b_end, f_end))\n"
                "        free = next_free\n"
                "    return free\n",
            ),
            (
                "tests/test_intervals.py",
                "import unittest\n"
                "from intervals import merge_intervals\n"
                "from calendar_ops import subtract_intervals\n\n"
                "class TestIntervals(unittest.TestCase):\n"
                "    def test_merge_touching_and_empty(self):\n"
                "        self.assertEqual(merge_intervals([(1, 3), (3, 5), (6, 6), (2, 4)]), [(1, 5)])\n"
                "        self.assertEqual(merge_intervals([(5, 5), (4, 2)]), [])\n\n"
                "    def test_subtract_middle_split(self):\n"
                "        self.assertEqual(\n"
                "            subtract_intervals([(9, 17)], [(11, 12), (14, 15)]),\n"
                "            [(9, 11), (12, 14), (15, 17)],\n"
                "        )\n\n"
                "    def test_subtract_edges_and_full_cover(self):\n"
                "        self.assertEqual(subtract_intervals([(0, 10), (10, 20)], [(0, 5), (15, 25)]), [(5, 15)])\n"
                "        self.assertEqual(subtract_intervals([(2, 8)], [(0, 10)]), [])\n",
            ),
        ),
        protected_files=("tests/test_intervals.py",),
        test_command=(sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"),
        reference_files=(
            (
                "intervals.py",
                "def merge_intervals(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
                "    valid = sorted((s, e) for s, e in spans if s < e)\n"
                "    if not valid:\n"
                "        return []\n"
                "    out = [valid[0]]\n"
                "    for start, end in valid[1:]:\n"
                "        prev_s, prev_e = out[-1]\n"
                "        if start <= prev_e:\n"
                "            out[-1] = (prev_s, max(prev_e, end))\n"
                "        else:\n"
                "            out.append((start, end))\n"
                "    return out\n",
            ),
            (
                "calendar_ops.py",
                "from intervals import merge_intervals\n\n"
                "def subtract_intervals(\n"
                "    base: list[tuple[int, int]],\n"
                "    busy: list[tuple[int, int]],\n"
                ") -> list[tuple[int, int]]:\n"
                "    free = merge_intervals(base)\n"
                "    for b_start, b_end in merge_intervals(busy):\n"
                "        next_free: list[tuple[int, int]] = []\n"
                "        for f_start, f_end in free:\n"
                "            if b_end <= f_start or b_start >= f_end:\n"
                "                next_free.append((f_start, f_end))\n"
                "            else:\n"
                "                if b_start > f_start:\n"
                "                    next_free.append((f_start, b_start))\n"
                "                if b_end < f_end:\n"
                "                    next_free.append((b_end, f_end))\n"
                "        free = next_free\n"
                "    return free\n",
            ),
        ),
    ),
    ControlTask(
        id="ctrl-py-ini-parser",
        starter_failure="FAIL: test_chained_interpolation",
        language="python",
        title="INI Parser with Quoted `#` & `${key}` Interpolation",
        prompt=(
            "Fix `parser.py` and `resolver.py` so all tests pass:\n"
            "1. Inline `#` comments in `parser.py` must NOT strip `#` characters inside double-quoted values "
            '(e.g. `color = "#ff00aa" # accent` parses as `#ff00aa`).\n'
            "2. `resolve_section(config, section)` in `resolver.py` must recursively expand `${key}` references "
            "within the section and raise `ValueError` on cyclic references.\n"
            "Run `python3 -m unittest discover -s tests -v` via `shell` to verify."
        ),
        files=(
            (
                "parser.py",
                "def parse_ini(text: str) -> dict[str, dict[str, str]]:\n"
                "    sections: dict[str, dict[str, str]] = {}\n"
                "    current = 'default'\n"
                "    sections[current] = {}\n"
                "    for raw_line in text.splitlines():\n"
                "        line = raw_line.split('#', 1)[0].strip()\n"
                "        if not line:\n"
                "            continue\n"
                "        if line.startswith('[') and line.endswith(']'):\n"
                "            current = line[1:-1].strip()\n"
                "            sections.setdefault(current, {})\n"
                "            continue\n"
                "        if '=' in line:\n"
                "            key, val = line.split('=', 1)\n"
                "            sections[current][key.strip()] = val.strip().strip('\"')\n"
                "    return sections\n",
            ),
            (
                "resolver.py",
                "import re\n\n"
                "VAR_RE = re.compile(r'\\$\\{([A-Za-z0-9_]+)\\}')\n\n"
                "def resolve_section(config: dict[str, dict[str, str]], section: str) -> dict[str, str]:\n"
                "    raw = config[section]\n"
                "    out: dict[str, str] = {}\n"
                "    for k, v in raw.items():\n"
                "        out[k] = VAR_RE.sub(lambda m: raw[m.group(1)], v)\n"
                "    return out\n",
            ),
            (
                "tests/test_ini.py",
                "import unittest\n"
                "from parser import parse_ini\n"
                "from resolver import resolve_section\n\n"
                "class TestIni(unittest.TestCase):\n"
                "    def test_quoted_hash_preserved(self):\n"
                "        doc = '[theme]\\ncolor = \"#ff00aa\" # accent\\nplain = ok # note\\n'\n"
                "        cfg = parse_ini(doc)\n"
                "        self.assertEqual(cfg['theme']['color'], '#ff00aa')\n"
                "        self.assertEqual(cfg['theme']['plain'], 'ok')\n\n"
                "    def test_chained_interpolation(self):\n"
                "        cfg = {'app': {'root': '/srv', 'data': '${root}/data', 'db': '${data}/app.db'}}\n"
                "        res = resolve_section(cfg, 'app')\n"
                "        self.assertEqual(res['db'], '/srv/data/app.db')\n\n"
                "    def test_cycle_raises(self):\n"
                "        cfg = {'bad': {'a': '${b}', 'b': '${a}'}}\n"
                "        with self.assertRaises(ValueError):\n"
                "            resolve_section(cfg, 'bad')\n",
            ),
        ),
        protected_files=("tests/test_ini.py",),
        test_command=(sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"),
        reference_files=(
            (
                "parser.py",
                "def _strip_comment(line: str) -> str:\n"
                "    in_quotes = False\n"
                "    for i, ch in enumerate(line):\n"
                "        if ch == '\"':\n"
                "            in_quotes = not in_quotes\n"
                "        elif ch == '#' and not in_quotes:\n"
                "            return line[:i]\n"
                "    return line\n\n"
                "def parse_ini(text: str) -> dict[str, dict[str, str]]:\n"
                "    sections: dict[str, dict[str, str]] = {'default': {}}\n"
                "    current = 'default'\n"
                "    for raw_line in text.splitlines():\n"
                "        line = _strip_comment(raw_line).strip()\n"
                "        if not line:\n"
                "            continue\n"
                "        if line.startswith('[') and line.endswith(']'):\n"
                "            current = line[1:-1].strip()\n"
                "            sections.setdefault(current, {})\n"
                "            continue\n"
                "        if '=' in line:\n"
                "            key, val = line.split('=', 1)\n"
                "            val = val.strip()\n"
                "            if len(val) >= 2 and val[0] == '\"' and val[-1] == '\"':\n"
                "                val = val[1:-1]\n"
                "            sections[current][key.strip()] = val\n"
                "    return sections\n",
            ),
            (
                "resolver.py",
                "import re\n\n"
                "VAR_RE = re.compile(r'\\$\\{([A-Za-z0-9_]+)\\}')\n\n"
                "def resolve_section(config: dict[str, dict[str, str]], section: str) -> dict[str, str]:\n"
                "    raw = config[section]\n"
                "    cache: dict[str, str] = {}\n\n"
                "    def resolve_key(key: str, stack: set[str]) -> str:\n"
                "        if key in cache:\n"
                "            return cache[key]\n"
                "        if key in stack:\n"
                "            raise ValueError(f'cyclic reference involving {key}')\n"
                "        if key not in raw:\n"
                "            raise KeyError(key)\n"
                "        stack.add(key)\n"
                "        val = VAR_RE.sub(lambda m: resolve_key(m.group(1), stack), raw[key])\n"
                "        stack.remove(key)\n"
                "        cache[key] = val\n"
                "        return val\n\n"
                "    return {k: resolve_key(k, set()) for k in raw}\n",
            ),
        ),
    ),
)


# Retain the original graders and their training exclusions. These three
# share algorithm families with Blood, so exclude them from active Control.
REGRESSION_CONTROL_TASKS: tuple[ControlTask, ...] = (
    ControlTask(
        id="ctrl-rs-ring-buffer",
        starter_failure="test overwrite_evicts_oldest ... FAILED",
        language="rust",
        title="Rust Fixed-Capacity RingBuffer<T>",
        prompt=(
            "Fix `src/lib.rs` so `cargo test --offline` passes:\n"
            "1. `push_overwrite(&mut self, value: T) -> Option<T>` must return `Some(evicted)` when the buffer is full, "
            "advancing `head` properly so FIFO order is preserved.\n"
            "2. `pop(&mut self) -> Option<T>` must return `None` when empty and wrap `head` modulo capacity.\n"
            "Run `cargo test --offline` via `shell` to verify."
        ),
        files=(
            ("Cargo.toml", _cargo_toml("ring_buffer")),
            (
                "src/lib.rs",
                "pub struct RingBuffer<T> {\n"
                "    buf: Vec<Option<T>>,\n"
                "    head: usize,\n"
                "    len: usize,\n"
                "}\n\n"
                "impl<T> RingBuffer<T> {\n"
                "    pub fn new(capacity: usize) -> Self {\n"
                "        assert!(capacity > 0, \"capacity must be positive\");\n"
                "        let mut buf = Vec::with_capacity(capacity);\n"
                "        for _ in 0..capacity {\n"
                "            buf.push(None);\n"
                "        }\n"
                "        Self { buf, head: 0, len: 0 }\n"
                "    }\n\n"
                "    pub fn len(&self) -> usize { self.len }\n"
                "    pub fn is_empty(&self) -> bool { self.len == 0 }\n\n"
                "    pub fn push_overwrite(&mut self, value: T) -> Option<T> {\n"
                "        let cap = self.buf.len();\n"
                "        let idx = (self.head + self.len) % cap;\n"
                "        let evicted = self.buf[idx].replace(value);\n"
                "        if self.len < cap {\n"
                "            self.len += 1;\n"
                "        }\n"
                "        evicted\n"
                "    }\n\n"
                "    pub fn pop(&mut self) -> Option<T> {\n"
                "        if self.len == 0 {\n"
                "            return None;\n"
                "        }\n"
                "        let item = self.buf[self.head].take();\n"
                "        self.head += 1;\n"
                "        self.len -= 1;\n"
                "        item\n"
                "    }\n"
                "}\n",
            ),
            (
                "tests/integration.rs",
                "use ring_buffer::RingBuffer;\n\n"
                "#[test]\n"
                "fn fifo_and_wraparound() {\n"
                "    let mut rb = RingBuffer::new(3);\n"
                "    assert_eq!(rb.push_overwrite(1), None);\n"
                "    assert_eq!(rb.push_overwrite(2), None);\n"
                "    assert_eq!(rb.pop(), Some(1));\n"
                "    assert_eq!(rb.push_overwrite(3), None);\n"
                "    assert_eq!(rb.push_overwrite(4), None);\n"
                "    assert_eq!(rb.pop(), Some(2));\n"
                "    assert_eq!(rb.pop(), Some(3));\n"
                "    assert_eq!(rb.pop(), Some(4));\n"
                "    assert_eq!(rb.pop(), None);\n"
                "}\n\n"
                "#[test]\n"
                "fn overwrite_evicts_oldest() {\n"
                "    let mut rb = RingBuffer::new(2);\n"
                "    assert_eq!(rb.push_overwrite(10), None);\n"
                "    assert_eq!(rb.push_overwrite(20), None);\n"
                "    assert_eq!(rb.push_overwrite(30), Some(10));\n"
                "    assert_eq!(rb.push_overwrite(40), Some(20));\n"
                "    assert_eq!(rb.len(), 2);\n"
                "    assert_eq!(rb.pop(), Some(30));\n"
                "    assert_eq!(rb.pop(), Some(40));\n"
                "}\n",
            ),
        ),
        protected_files=("Cargo.toml", "tests/integration.rs"),
        test_command=("cargo", "test", "--offline"),
        reference_files=(
            (
                "src/lib.rs",
                "pub struct RingBuffer<T> {\n"
                "    buf: Vec<Option<T>>,\n"
                "    head: usize,\n"
                "    len: usize,\n"
                "}\n\n"
                "impl<T> RingBuffer<T> {\n"
                "    pub fn new(capacity: usize) -> Self {\n"
                "        assert!(capacity > 0, \"capacity must be positive\");\n"
                "        let mut buf = Vec::with_capacity(capacity);\n"
                "        for _ in 0..capacity {\n"
                "            buf.push(None);\n"
                "        }\n"
                "        Self { buf, head: 0, len: 0 }\n"
                "    }\n\n"
                "    pub fn len(&self) -> usize { self.len }\n"
                "    pub fn is_empty(&self) -> bool { self.len == 0 }\n\n"
                "    pub fn push_overwrite(&mut self, value: T) -> Option<T> {\n"
                "        let cap = self.buf.len();\n"
                "        let idx = (self.head + self.len) % cap;\n"
                "        let evicted = self.buf[idx].replace(value);\n"
                "        if self.len < cap {\n"
                "            self.len += 1;\n"
                "        } else {\n"
                "            self.head = (self.head + 1) % cap;\n"
                "        }\n"
                "        evicted\n"
                "    }\n\n"
                "    pub fn pop(&mut self) -> Option<T> {\n"
                "        if self.len == 0 {\n"
                "            return None;\n"
                "        }\n"
                "        let cap = self.buf.len();\n"
                "        let item = self.buf[self.head].take();\n"
                "        self.head = (self.head + 1) % cap;\n"
                "        self.len -= 1;\n"
                "        item\n"
                "    }\n"
                "}\n",
            ),
        ),
    ),
    ControlTask(
        id="ctrl-rs-rle-codec",
        starter_failure="test long_run_splits_at_255 ... FAILED",
        language="rust",
        title="Rust Byte Run-Length Codec (chunking + error handling)",
        prompt=(
            "Fix `src/lib.rs` so `cargo test --offline` passes:\n"
            "1. `encode(input: &[u8]) -> Vec<u8>` emits `(count: u8, byte: u8)` pairs and must split runs longer than "
            "255 into multiple chunks instead of overflowing `u8`.\n"
            "2. `decode(input: &[u8]) -> Result<Vec<u8>, DecodeError>` must return `Err(DecodeError::OddLength)` on "
            "odd-length inputs and `Err(DecodeError::ZeroCount)` if any run count is `0`.\n"
            "Run `cargo test --offline` via `shell` to verify."
        ),
        files=(
            ("Cargo.toml", _cargo_toml("rle_codec")),
            (
                "src/lib.rs",
                "#[derive(Debug, PartialEq, Eq)]\n"
                "pub enum DecodeError {\n"
                "    OddLength,\n"
                "    ZeroCount,\n"
                "}\n\n"
                "pub fn encode(input: &[u8]) -> Vec<u8> {\n"
                "    if input.is_empty() {\n"
                "        return Vec::new();\n"
                "    }\n"
                "    let mut out = Vec::new();\n"
                "    let mut cur = input[0];\n"
                "    let mut count: u8 = 1;\n"
                "    for &b in &input[1..] {\n"
                "        if b == cur {\n"
                "            count = count.wrapping_add(1);\n"
                "        } else {\n"
                "            out.push(count);\n"
                "            out.push(cur);\n"
                "            cur = b;\n"
                "            count = 1;\n"
                "        }\n"
                "    }\n"
                "    out.push(count);\n"
                "    out.push(cur);\n"
                "    out\n"
                "}\n\n"
                "pub fn decode(input: &[u8]) -> Result<Vec<u8>, DecodeError> {\n"
                "    let mut out = Vec::new();\n"
                "    for chunk in input.chunks_exact(2) {\n"
                "        for _ in 0..chunk[0] {\n"
                "            out.push(chunk[1]);\n"
                "        }\n"
                "    }\n"
                "    Ok(out)\n"
                "}\n",
            ),
            (
                "tests/integration.rs",
                "use rle_codec::{decode, encode, DecodeError};\n\n"
                "#[test]\n"
                "fn adjacent_distinct_bytes() {\n"
                "    assert_eq!(encode(&[1, 2]), vec![1, 1, 1, 2]);\n"
                "}\n\n"
                "#[test]\n"
                "fn long_run_splits_at_255() {\n"
                "    let src = vec![b'A'; 300];\n"
                "    let enc = encode(&src);\n"
                "    assert_eq!(enc, vec![255, b'A', 45, b'A']);\n"
                "    assert_eq!(decode(&enc), Ok(src));\n"
                "}\n\n"
                "#[test]\n"
                "fn rejects_malformed_inputs() {\n"
                "    assert_eq!(decode(&[3]), Err(DecodeError::OddLength));\n"
                "    assert_eq!(decode(&[0, b'x']), Err(DecodeError::ZeroCount));\n"
                "    assert_eq!(decode(&[]), Ok(Vec::new()));\n"
                "}\n",
            ),
        ),
        protected_files=("Cargo.toml", "tests/integration.rs"),
        test_command=("cargo", "test", "--offline"),
        reference_files=(
            (
                "src/lib.rs",
                "#[derive(Debug, PartialEq, Eq)]\n"
                "pub enum DecodeError {\n"
                "    OddLength,\n"
                "    ZeroCount,\n"
                "}\n\n"
                "pub fn encode(input: &[u8]) -> Vec<u8> {\n"
                "    if input.is_empty() {\n"
                "        return Vec::new();\n"
                "    }\n"
                "    let mut out = Vec::new();\n"
                "    let mut cur = input[0];\n"
                "    let mut count: u8 = 1;\n"
                "    for &b in &input[1..] {\n"
                "        if b == cur && count < 255 {\n"
                "            count += 1;\n"
                "        } else {\n"
                "            out.push(count);\n"
                "            out.push(cur);\n"
                "            cur = b;\n"
                "            count = 1;\n"
                "        }\n"
                "    }\n"
                "    out.push(count);\n"
                "    out.push(cur);\n"
                "    out\n"
                "}\n\n"
                "pub fn decode(input: &[u8]) -> Result<Vec<u8>, DecodeError> {\n"
                "    if input.len() % 2 != 0 {\n"
                "        return Err(DecodeError::OddLength);\n"
                "    }\n"
                "    let mut out = Vec::new();\n"
                "    for chunk in input.chunks_exact(2) {\n"
                "        if chunk[0] == 0 {\n"
                "            return Err(DecodeError::ZeroCount);\n"
                "        }\n"
                "        for _ in 0..chunk[0] {\n"
                "            out.push(chunk[1]);\n"
                "        }\n"
                "    }\n"
                "    Ok(out)\n"
                "}\n",
            ),
        ),
    ),
    ControlTask(
        id="ctrl-rs-topo-deps",
        starter_failure="test detects_cycle ... FAILED",
        language="rust",
        title="Rust Lexicographical Topological Sort",
        prompt=(
            "Fix `src/lib.rs` so `cargo test --offline` passes:\n"
            "1. `topo_sort(nodes: &[&str], edges: &[(&str, &str)]) -> Result<Vec<String>, &'static str>` "
            "must return the lexicographically smallest valid topological order (use a min-order ready set such as `BTreeSet`).\n"
            "2. Duplicate edges `(u, v)` must not double-count in-degrees.\n"
            "3. Return `Err(\"cycle\")` when a cycle prevents visiting all nodes.\n"
            "Run `cargo test --offline` via `shell` to verify."
        ),
        files=(
            ("Cargo.toml", _cargo_toml("topo_deps")),
            (
                "src/lib.rs",
                "use std::collections::{BTreeMap, VecDeque};\n\n"
                "pub fn topo_sort(nodes: &[&str], edges: &[(&str, &str)]) -> Result<Vec<String>, &'static str> {\n"
                "    let mut indeg: BTreeMap<&str, usize> = BTreeMap::new();\n"
                "    let mut adj: BTreeMap<&str, Vec<&str>> = BTreeMap::new();\n"
                "    for &n in nodes {\n"
                "        indeg.entry(n).or_insert(0);\n"
                "        adj.entry(n).or_default();\n"
                "    }\n"
                "    for &(u, v) in edges {\n"
                "        adj.entry(u).or_default().push(v);\n"
                "        *indeg.entry(v).or_insert(0) += 1;\n"
                "    }\n"
                "    let mut ready: VecDeque<&str> = indeg\n"
                "        .iter()\n"
                "        .filter_map(|(&k, &d)| if d == 0 { Some(k) } else { None })\n"
                "        .collect();\n"
                "    let mut order = Vec::new();\n"
                "    while let Some(u) = ready.pop_front() {\n"
                "        order.push(u.to_string());\n"
                "        if let Some(nbrs) = adj.get(u) {\n"
                "            for &v in nbrs {\n"
                "                let d = indeg.get_mut(v).unwrap();\n"
                "                *d -= 1;\n"
                "                if *d == 0 {\n"
                "                    ready.push_back(v);\n"
                "                }\n"
                "            }\n"
                "        }\n"
                "    }\n"
                "    Ok(order)\n"
                "}\n",
            ),
            (
                "tests/integration.rs",
                "use topo_deps::topo_sort;\n\n"
                "#[test]\n"
                "fn lex_smallest_and_dedup_edges() {\n"
                "    let nodes = [\"d\", \"b\", \"a\", \"c\"];\n"
                "    let edges = [(\"b\", \"a\"), (\"b\", \"a\"), (\"c\", \"d\")];\n"
                "    let res = topo_sort(&nodes, &edges).unwrap();\n"
                "    assert_eq!(res, vec![\"b\", \"a\", \"c\", \"d\"]);\n"
                "}\n\n"
                "#[test]\n"
                "fn detects_cycle() {\n"
                "    let nodes = [\"a\", \"b\", \"c\"];\n"
                "    let edges = [(\"a\", \"b\"), (\"b\", \"c\"), (\"c\", \"a\")];\n"
                "    assert_eq!(topo_sort(&nodes, &edges), Err(\"cycle\"));\n"
                "}\n",
            ),
        ),
        protected_files=("Cargo.toml", "tests/integration.rs"),
        test_command=("cargo", "test", "--offline"),
        reference_files=(
            (
                "src/lib.rs",
                "use std::collections::{BTreeMap, BTreeSet};\n\n"
                "pub fn topo_sort(nodes: &[&str], edges: &[(&str, &str)]) -> Result<Vec<String>, &'static str> {\n"
                "    let mut indeg: BTreeMap<&str, usize> = BTreeMap::new();\n"
                "    let mut adj: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();\n"
                "    for &n in nodes {\n"
                "        indeg.entry(n).or_insert(0);\n"
                "        adj.entry(n).or_default();\n"
                "    }\n"
                "    for &(u, v) in edges {\n"
                "        if adj.entry(u).or_default().insert(v) {\n"
                "            *indeg.entry(v).or_insert(0) += 1;\n"
                "        }\n"
                "    }\n"
                "    let mut ready: BTreeSet<&str> = indeg\n"
                "        .iter()\n"
                "        .filter_map(|(&k, &d)| if d == 0 { Some(k) } else { None })\n"
                "        .collect();\n"
                "    let mut order = Vec::new();\n"
                "    while let Some(u) = ready.pop_first() {\n"
                "        order.push(u.to_string());\n"
                "        if let Some(nbrs) = adj.get(u) {\n"
                "            for &v in nbrs {\n"
                "                let d = indeg.get_mut(v).unwrap();\n"
                "                *d -= 1;\n"
                "                if *d == 0 {\n"
                "                    ready.insert(v);\n"
                "                }\n"
                "            }\n"
                "        }\n"
                "    }\n"
                "    if order.len() != indeg.len() {\n"
                "        return Err(\"cycle\");\n"
                "    }\n"
                "    Ok(order)\n"
                "}\n",
            ),
        ),
    ),
)

_RUST_BASE_TASKS: tuple[ControlTask, ...] = (
    ControlTask(
        id="ctrl-rs-glob-match",
        starter_failure="test char_classes_and_ranges ... FAILED",
        language="rust",
        title="Rust Glob Matcher (`*`, `?`, `[a-z]` classes)",
        prompt=(
            "Fix `src/lib.rs` so `cargo test --offline` passes:\n"
            "1. Support `*` (0 or more chars), `?` (exactly 1 char), and `[a-z]` inclusive character ranges "
            "(as well as literal sets like `[abc]`).\n"
            "2. Fix the greedy `*` backtracking bug when multiple `*` wildcards appear.\n"
            "Run `cargo test --offline` via `shell` to verify."
        ),
        files=(
            ("Cargo.toml", _cargo_toml("glob_match")),
            (
                "src/lib.rs",
                "pub fn glob_match(pattern: &str, text: &str) -> bool {\n"
                "    let p: Vec<char> = pattern.chars().collect();\n"
                "    let t: Vec<char> = text.chars().collect();\n"
                "    match_rec(&p, &t)\n"
                "}\n\n"
                "fn match_rec(p: &[char], t: &[char]) -> bool {\n"
                "    match (p.first(), t.first()) {\n"
                "        (None, None) => true,\n"
                "        (Some('*'), _) => match_rec(&p[1..], t),\n"
                "        (Some('?'), Some(_)) => match_rec(&p[1..], &t[1..]),\n"
                "        (Some(pc), Some(tc)) if pc == tc => match_rec(&p[1..], &t[1..]),\n"
                "        _ => false,\n"
                "    }\n"
                "}\n",
            ),
            (
                "tests/integration.rs",
                "use glob_match::glob_match;\n\n"
                "#[test]\n"
                "fn star_and_question() {\n"
                "    assert!(glob_match(\"src/*.rs\", \"src/main.rs\"));\n"
                "    assert!(glob_match(\"a*b*c\", \"axxxbyyyc\"));\n"
                "    assert!(!glob_match(\"a*b*c\", \"axxxbyyy\"));\n"
                "    assert!(glob_match(\"file_?.txt\", \"file_7.txt\"));\n"
                "    assert!(!glob_match(\"file_?.txt\", \"file_12.txt\"));\n"
                "}\n\n"
                "#[test]\n"
                "fn char_classes_and_ranges() {\n"
                "    assert!(glob_match(\"v[0-9].[0-9]\", \"v2.9\"));\n"
                "    assert!(!glob_match(\"v[0-9].[0-9]\", \"va.9\"));\n"
                "    assert!(glob_match(\"[abc]*[0-3]\", \"b_mid_3\"));\n"
                "    assert!(!glob_match(\"[abc]*[0-3]\", \"b_mid_4\"));\n"
                "}\n",
            ),
        ),
        protected_files=("Cargo.toml", "tests/integration.rs"),
        test_command=("cargo", "test", "--offline"),
        reference_files=(
            (
                "src/lib.rs",
                "pub fn glob_match(pattern: &str, text: &str) -> bool {\n"
                "    let p: Vec<char> = pattern.chars().collect();\n"
                "    let t: Vec<char> = text.chars().collect();\n"
                "    match_rec(&p, &t)\n"
                "}\n\n"
                "fn match_class(cls: &[char], ch: char) -> bool {\n"
                "    let mut i = 0;\n"
                "    while i < cls.len() {\n"
                "        if i + 2 < cls.len() && cls[i + 1] == '-' {\n"
                "            if (cls[i]..=cls[i + 2]).contains(&ch) {\n"
                "                return true;\n"
                "            }\n"
                "            i += 3;\n"
                "        } else {\n"
                "            if cls[i] == ch {\n"
                "                return true;\n"
                "            }\n"
                "            i += 1;\n"
                "        }\n"
                "    }\n"
                "    false\n"
                "}\n\n"
                "fn match_rec(p: &[char], t: &[char]) -> bool {\n"
                "    match p.first() {\n"
                "        None => t.is_empty(),\n"
                "        Some('*') => {\n"
                "            match_rec(&p[1..], t) || (!t.is_empty() && match_rec(p, &t[1..]))\n"
                "        }\n"
                "        Some('?') => !t.is_empty() && match_rec(&p[1..], &t[1..]),\n"
                "        Some('[') => {\n"
                "            if let (Some(close), Some(&tc)) = (p.iter().position(|&c| c == ']'), t.first()) {\n"
                "                match_class(&p[1..close], tc) && match_rec(&p[close + 1..], &t[1..])\n"
                "            } else {\n"
                "                false\n"
                "            }\n"
                "        }\n"
                "        Some(&pc) => t.first() == Some(&pc) && match_rec(&p[1..], &t[1..]),\n"
                "    }\n"
                "}\n",
            ),
        ),
    ),
)

PYTHON_CONTROL_TASKS = _PYTHON_BASE_TASKS + PYTHON_HARD_TASKS
RUST_CONTROL_TASKS = _RUST_BASE_TASKS + RUST_REPLACEMENTS + RUST_HARD_TASKS
HARD_CONTROL_TASKS = PYTHON_HARD_TASKS + RUST_HARD_TASKS
ALL_CONTROL_TASKS = _PYTHON_BASE_TASKS + _RUST_BASE_TASKS + RUST_REPLACEMENTS + HARD_CONTROL_TASKS


def get_control_tasks(language: str | None = None) -> list[ControlTask]:
    """Return all control tasks, optionally filtered to 'python' or 'rust'."""
    if language is None:
        return list(ALL_CONTROL_TASKS)
    return [t for t in ALL_CONTROL_TASKS if t.language == language]


def _grade_control_files(
    task: ControlTask, files: dict[str, str], *, timeout_s: float, include_hidden: bool = True,
) -> GradeResult:
    """Run only declared sources and pristine tests, without inherited build artifacts."""
    clean = dict(task.files)
    for name in clean.keys() - set(task.protected_files):
        if name not in files:
            return GradeResult(task.id, False, None, None, f"Missing source: {name}", 0)
        clean[name] = files[name]
    if include_hidden and task.hidden_tests:
        if task.language == "python":
            clean["tests/test_hidden.py"] = task.hidden_tests
        else:
            clean["tests/integration.rs"] += "\nmod held_back {\n" + task.hidden_tests + "\n}\n"

    with tempfile.TemporaryDirectory(prefix="ctrl_grade_") as tmp:
        grading = OpenCodeWorkspace(Path(tmp), files=clean)
        out = run_cmd(task.test_command, cwd=grading.root, timeout_s=timeout_s)

    # A successful exit before discovery or during a test is not a passing run.
    tests = "\n".join(text for name, text in clean.items() if name.startswith("tests/"))
    if task.language == "python":
        expected = re.findall(r"def (test_\w+)\(", tests)
        passed = re.findall(r"^(\w+) \(.+\) \.\.\. ok$", out.stderr, re.MULTILINE)
    else:
        expected = re.findall(r"#\[test\]\s*fn (\w+)\(", tests)
        passed = re.findall(r"^test (?:held_back::)?(\w+) \.\.\. ok$", out.stdout, re.MULTILINE)
    ok = out.ok and bool(expected) and set(expected) <= set(passed)
    diag = "" if ok else "\n".join(p for p in (out.stdout.strip(), out.stderr.strip()) if p)
    if out.ok and not ok:
        diag = f"Missing passing test results: {sorted(set(expected) - set(passed))}\n{diag}"
    return GradeResult(
        task_id=task.id,
        check_ok=ok,
        test_ok=ok,
        negative_rejects_ok=None,
        interface_ok=None,
        diagnostic=diag,
        wall_ms=out.wall_ms,
    )


def grade_control_workspace(task: ControlTask, root: Path, *, timeout_s: float = 60.0) -> GradeResult:
    """Export the candidate from root without installing hidden checks there."""
    workspace = OpenCodeWorkspace(root, files={}, protected_files=frozenset(task.protected_files))
    files, _ = workspace.submission(dict(task.files))
    return _grade_control_files(task, files, timeout_s=timeout_s)


def verify_control_task(task: ControlTask, *, timeout_s: float = 60.0) -> tuple[bool, bool, str]:
    """Return (starter and no-op fail as intended, reference passes, diagnostic)."""
    files = dict(task.files)
    starter = _grade_control_files(task, files, include_hidden=False, timeout_s=timeout_s)
    reference = _grade_control_files(task, files | dict(task.reference_files), timeout_s=timeout_s)
    noop = evaluate_control_task(
        task, model="no-op", turn_fn=lambda *_: ModelTurn("", []), max_turns=1, timeout_s=timeout_s,
    ).attempts[0].grade
    errors = [
        f"{label} did not fail on {task.starter_failure!r}:\n{grade.diagnostic}"
        for label, grade in (("starter", starter), ("no-op", noop))
        if grade.passed or task.starter_failure not in grade.diagnostic
    ]
    return not errors, reference.passed, "\n".join([*errors, reference.diagnostic]).strip()


def build_control_messages(task: ControlTask) -> list[dict[str, Any]]:
    """Build initial OpenCode system + user messages for a non-Blood control task."""
    cmd_str = " ".join(
        "python3" if part == sys.executable else part for part in task.test_command
    )
    system = (
        f"You are operating inside an OpenCode workspace for a {task.language} project. "
        "All file paths are relative to the workspace root; do not use `/workspace` or absolute paths. "
        "Test files are read-only. Use the provided tools (`read`, `grep`, `glob`, `edit`, `write`, `shell`) "
        f"to inspect the files, make surgical edits, and run `{cmd_str}` via `shell` to verify. "
        "Stop calling tools once all tests pass."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Task: {task.title}\n\n{task.prompt}"},
    ]


def evaluate_control_task(
    task: ControlTask,
    *,
    model: str,
    turn_fn: Callable[[list[dict[str, Any]], list[dict[str, Any]]], ModelTurn],
    max_turns: int = 24,
    timeout_s: float = 60.0,
) -> TaskRun:
    """Run the OpenCode multi-turn tool loop on one non-Blood control task."""
    def grade(files: dict[str, str]) -> GradeResult:
        return _grade_control_files(task, files, timeout_s=timeout_s)

    return evaluate_build(
        task, messages=build_control_messages(task), model=model, turn_fn=turn_fn,
        max_turns=max_turns, timeout_s=timeout_s, grade=grade,
    )


class BuildTask(Protocol):
    id: str
    language: str
    files: tuple[tuple[str, str], ...]
    protected_files: tuple[str, ...]


def evaluate_build(
    task: BuildTask,
    *,
    messages: list[dict[str, Any]],
    model: str,
    turn_fn: Callable[[list[dict[str, Any]], list[dict[str, Any]]], ModelTurn],
    max_turns: int,
    timeout_s: float,
    grade: Callable[[dict[str, str]], GradeResult],
    blood_cmd: str = "blood",
) -> TaskRun:
    """Shared fixed-budget Build loop. Grade only the exported submission."""
    trace: list[ToolCallRecord] = []
    total_model_ms = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    last_finish_reason = ""
    last_content = ""
    turns_used = 0
    if max_turns < 1:
        raise ValueError("max_turns must be positive")

    with tempfile.TemporaryDirectory(prefix=f"ctrl_oc_{task.id}_") as tmp:
        ws = OpenCodeWorkspace(
            Path(tmp),
            files=dict(task.files),
            protected_files=frozenset(task.protected_files),
            shell_timeout_s=timeout_s,
            blood_cmd=blood_cmd,
        )
        for turn_idx in range(1, max_turns + 1):
            turns_used = turn_idx
            turn = turn_fn(messages, CONTROL_OPENCODE_TOOLS)
            total_model_ms += turn.wall_ms
            total_prompt_tokens += turn.prompt_tokens
            total_completion_tokens += turn.completion_tokens
            if turn.finish_reason:
                last_finish_reason = turn.finish_reason
            last_content = turn.content

            assistant_msg: dict[str, Any] = {"role": "assistant", "content": turn.content}
            if turn.tool_calls:
                assistant_msg["tool_calls"] = turn.tool_calls
            messages.append(assistant_msg)

            if not turn.tool_calls:
                break

            for call_idx, call in enumerate(turn.tool_calls, start=1):
                call_id = str(call.get("id") or f"call_{turn_idx}_{call_idx}")
                fn_obj = call.get("function") or {}
                tool_name = str(fn_obj.get("name", ""))
                raw_args = fn_obj.get("arguments", "{}")
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                    except json.JSONDecodeError as exc:
                        result_text = f"Error: malformed JSON arguments: {exc}"
                        trace.append(
                            ToolCallRecord(
                                turn=turn_idx,
                                tool=tool_name,
                                ok=False,
                                wall_ms=0,
                                summary=result_text[:120],
                            )
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": call_id,
                                "name": tool_name,
                                "content": result_text,
                            }
                        )
                        continue
                elif isinstance(raw_args, dict):
                    parsed_args = raw_args
                else:
                    parsed_args = {}

                t0 = time.perf_counter()
                ok, result_text = ws.dispatch(tool_name, parsed_args)
                tool_ms = int((time.perf_counter() - t0) * 1000)
                first_line = result_text.splitlines()[0] if result_text else ""
                trace.append(
                    ToolCallRecord(
                        turn=turn_idx,
                        tool=tool_name,
                        ok=ok,
                        wall_ms=tool_ms,
                        summary=first_line[:120],
                    )
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": tool_name,
                        "content": result_text,
                    }
                )

        files, diff = ws.submission(dict(task.files))
        verdict = grade(files)
        attempt = AttemptRecord(
            attempt=1,
            raw_response=last_content,
            extracted_code=diff,
            grade=verdict,
            prompt_tokens_est=_estimate_messages_tokens(messages),
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            finish_reason=last_finish_reason,
            effective_max_tokens=turn.effective_max_tokens,
            effective_temperature=turn.effective_temperature,
            wall_ms=total_model_ms,
        )
        return TaskRun(
            task_id=task.id,
            split="control" if isinstance(task, ControlTask) else "plan_build",
            family=f"control_{task.language}" if isinstance(task, ControlTask) else f"plan_{task.language}",
            context_mode="none",
            model=model,
            passed=verdict.passed,
            attempts=[attempt],
            harness=HarnessMode.OPENCODE.value,
            tool_turns=turns_used,
            edit_calls=ws.edit_calls,
            edit_successes=ws.edit_successes,
            edit_success_rate=ws.edit_success_rate,
            skill_loaded=False,
            tool_trace=trace,
        )
