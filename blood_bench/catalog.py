"""Task catalog adapting classic Liquid Haskell / Liquid ML refinements to Blood v0.0.28.

Pinned against Blood v0.0.28 (#43475fb3) and vendor/blood/SKILL.md.
Run `uv run blood-bench verify-refs` to confirm every reference solution passes
`blood check` + `blood test` and every negative refinement case is rejected.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache

from .algo_tasks import ALGO_EVAL_TASKS, ALGO_TRAIN_TASKS
from .confirm_tasks import CONFIRM_TASKS
from .schema import Split, Task, TaskFamily
from .train_tasks import TRAIN_TASKS

# Compact (~60-word) discrete KV anchor naming Blood v0.0.28's core syntax and
# anti-Rust pitfalls. Populates full-attention KV caches and aligns query vectors
# q_t for non-decaying S_offset (O) or S0 adapters without the ~4.5k-tok SKILL.md.
TINY_ANCHOR_CORE = (
    "[Blood v0.0.28: no GC/lifetimes/`usize`/`let mut`/`as`; use `u64`, `let` (mutable), `.to_u64()`. "
    "Refinements: `type T = Base where self ...`, `T(x)` traps, `T.check(x)->Option<T>`. "
    "Options: `.Some(v)`, `.None`, `o ?? fb`. "
    "Effects: `fn f()->R needs { S } fails { E }`, `provide { L } { .. }`, `fail E`, `catch { .. }`. "
    "Closures: `{ x => body }`.]"
)

TINY_ANCHOR = TINY_ANCHOR_CORE[:-1] + " Output one ```blood block only.]"
TINY_ANCHOR_OPENCODE = TINY_ANCHOR_CORE

EVAL_TASKS: tuple[Task, ...] = (
    # ------------------------------------------------------------------
    # EVAL SPLIT (held-out; never used for PEFT distillation)
    # ------------------------------------------------------------------
    Task(
        id="eval-safe-div-nonzero",
        split=Split.EVAL,
        family=TaskFamily.SCALAR_REFINEMENT,
        title="Safe division with Pos and Nat refinements",
        provenance="LiquidHaskell (Vazou, Seidel, Jhala 2014): Pos / Nat div",
        prompt=(
            "In `namespace bench_task`, define `pub type Pos = i64 where self >= 1` "
            "and `pub type Nat = i64 where self >= 0 && self < 9223372036854775807` (preventing `y + 1` overflow). "
            "Implement `pub fn safe_div(num: i64, den: Pos) -> i64`, "
            "`pub fn div_succ(num: i64, y: Nat) -> i64` dividing `num` by `y + 1`, "
            "and `pub fn try_div(num: i64, den: i64) -> Option<i64>` using `Pos.check(den)`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub type Pos = i64 where self >= 1\n"
            "pub type Nat = i64 where self >= 0 && self < 9223372036854775807\n"
            "pub fn safe_div(num: i64, den: Pos) -> i64\n"
            "pub fn div_succ(num: i64, y: Nat) -> i64\n"
            "pub fn try_div(num: i64, den: i64) -> Option<i64>"
        ),
        test_harness=(
            'test "safe_div basic" {\n'
            "    assert safe_div(20, 4) == 5\n"
            "    assert safe_div(-15, 3) == -5\n"
            "    assert div_succ(10, 0) == 10\n"
            "    assert div_succ(10, 4) == 2\n"
            "    assert div_succ(10, 9223372036854775806) == 0\n"
            "    assert try_div(20, 4) == .Some(5)\n"
            "    assert try_div(20, 0) == .None\n"
            "    assert try_div(20, -2) == .None\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub type Pos = i64 where self >= 1\n"
            "pub type Nat = i64 where self >= 0 && self < 9223372036854775807\n\n"
            "pub fn safe_div(num: i64, den: Pos) -> i64 {\n"
            "    num / den\n"
            "}\n\n"
            "pub fn div_succ(num: i64, y: Nat) -> i64 {\n"
            "    let d: i64 = y + 1\n"
            "    safe_div(num, Pos(d))\n"
            "}\n\n"
            "pub fn try_div(num: i64, den: i64) -> Option<i64> {\n"
            "    if Pos.check(den) is .Some(d) {\n"
            "        .Some(safe_div(num, d))\n"
            "    } else {\n"
            "        .None\n"
            "    }\n"
            "}\n"
        ),
        negative_compile_cases=(
            'test "reject zero literal" { let _ = safe_div(10, 0) }',
            'test "reject negative pos literal" { let _ = safe_div(10, -3) }',
            'test "reject negative nat literal" { let _ = div_succ(10, -1) }',
            'test "reject max i64 nat literal" { let _ = div_succ(10, 9223372036854775807) }',
        ),
        required_signatures=(
            "pub type Pos",
            "pub type Nat",
            "pub fn safe_div(num: i64, den: Pos) -> i64",
            "pub fn div_succ(num: i64, y: Nat) -> i64",
            "pub fn try_div(num: i64, den: i64) -> Option<i64>",
        ),
        tags=("liquid-haskell", "scalar", "where"),
    ),
    Task(
        id="eval-month-quarter",
        split=Split.EVAL,
        family=TaskFamily.SCALAR_REFINEMENT,
        title="Bounded Month and exhaustive quarter match",
        provenance="Blood refinement-types canonical example & Liquid ML range types",
        prompt=(
            "In `namespace bench_task`, define `pub type Month = u8 where self >= 1 && self <= 12`. "
            "Implement `pub fn quarter(m: Month) -> str` returning \"Q1\", \"Q2\", \"Q3\", or \"Q4\" "
            "via exhaustive `match` listing literal month values 1 through 12 (no wildcard `_` arm), "
            "and `pub fn is_second_half(m: Month) -> bool`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub type Month = u8 where self >= 1 && self <= 12\n"
            "pub fn quarter(m: Month) -> str\n"
            "pub fn is_second_half(m: Month) -> bool"
        ),
        test_harness=(
            'test "quarter mapping" {\n'
            '    assert quarter(1) == "Q1" && quarter(2) == "Q1" && quarter(3) == "Q1"\n'
            '    assert quarter(4) == "Q2" && quarter(5) == "Q2" && quarter(6) == "Q2"\n'
            '    assert quarter(7) == "Q3" && quarter(8) == "Q3" && quarter(9) == "Q3"\n'
            '    assert quarter(10) == "Q4" && quarter(11) == "Q4" && quarter(12) == "Q4"\n'
            "    assert !is_second_half(1) && !is_second_half(6)\n"
            "    assert is_second_half(7) && is_second_half(12)\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub type Month = u8 where self >= 1 && self <= 12\n\n"
            "pub fn quarter(m: Month) -> str {\n"
            "    match m {\n"
            '        1 | 2 | 3 => "Q1",\n'
            '        4 | 5 | 6 => "Q2",\n'
            '        7 | 8 | 9 => "Q3",\n'
            '        10 | 11 | 12 => "Q4",\n'
            "    }\n"
            "}\n\n"
            "pub fn is_second_half(m: Month) -> bool {\n"
            "    m >= 7\n"
            "}\n"
        ),
        negative_compile_cases=(
            'test "reject month 0" { let _ = quarter(0) }',
            'test "reject month 13" { let _ = quarter(13) }',
        ),
        forbidden_patterns=(
            (r"(?:^|[,{\s])_\s*=>", "Forbidden wildcard `_ =>` arm in match"),
        ),
        required_signatures=(
            "pub type Month",
            "pub fn quarter(m: Month) -> str",
            "pub fn is_second_half(m: Month) -> bool",
        ),
        tags=("blood-idiom", "exhaustive-match", "where"),
    ),
    Task(
        id="eval-percentage-clamp",
        split=Split.EVAL,
        family=TaskFamily.SCALAR_REFINEMENT,
        title="Refined Percentage arithmetic and clamping",
        provenance="Liquid ML / DSolve bounded interval arithmetic",
        prompt=(
            "In `namespace bench_task`, define `pub type Pct = u64 where self <= 100`. "
            "Implement `pub fn clamp_pct(x: i64) -> Pct` clamping below 0 to 0 and above 100 to 100, "
            "`pub fn complement(p: Pct) -> Pct` returning `100 - p`, and "
            "`pub fn apply_discount(price: u64, pct: Pct) -> u64` returning `floor(price * (100 - pct) / 100)` "
            "without `u64` overflow across the full `u64` domain."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub type Pct = u64 where self <= 100\n"
            "pub fn clamp_pct(x: i64) -> Pct\n"
            "pub fn complement(p: Pct) -> Pct\n"
            "pub fn apply_discount(price: u64, pct: Pct) -> u64"
        ),
        test_harness=(
            'test "pct operations" {\n'
            "    assert clamp_pct(-5) == 0\n"
            "    assert clamp_pct(0) == 0\n"
            "    assert clamp_pct(42) == 42\n"
            "    assert clamp_pct(100) == 100\n"
            "    assert clamp_pct(999) == 100\n"
            "    assert complement(0) == 100\n"
            "    assert complement(25) == 75\n"
            "    assert complement(100) == 0\n"
            "    assert apply_discount(200, 15) == 170\n"
            "    assert apply_discount(100, 100) == 0\n"
            "    assert apply_discount(18446744073709551615, 0) == 18446744073709551615\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub type Pct = u64 where self <= 100\n\n"
            "pub fn clamp_pct(x: i64) -> Pct {\n"
            "    if x <= 0 {\n"
            "        0\n"
            "    } else if x >= 100 {\n"
            "        100\n"
            "    } else {\n"
            "        Pct(x.to_u64())\n"
            "    }\n"
            "}\n\n"
            "pub fn complement(p: Pct) -> Pct {\n"
            "    Pct(100 - p)\n"
            "}\n\n"
            "pub fn apply_discount(price: u64, pct: Pct) -> u64 {\n"
            "    let keep = 100 - pct\n"
            "    (price / 100) * keep + ((price % 100) * keep) / 100\n"
            "}\n"
        ),
        negative_compile_cases=(
            'test "reject pct 101" { let _ = complement(101) }',
        ),
        required_signatures=(
            "pub type Pct",
            "pub fn clamp_pct(x: i64) -> Pct",
            "pub fn complement(p: Pct) -> Pct",
            "pub fn apply_discount(price: u64, pct: Pct) -> u64",
        ),
        tags=("liquid-ml", "interval", "where"),
    ),
    Task(
        id="eval-bounded-vec-dot",
        split=Split.EVAL,
        family=TaskFamily.COLLECTION_BOUNDS,
        title="Bounds-safe sparse vector dot product",
        provenance="LiquidHaskell Tutorial 05 (SparseN) & Bounding Vectors (2013)",
        prompt=(
            "In `namespace bench_task`, define `@derive(Copy, std.Eq) pub struct Entry { pub idx: u64, pub val: i64 }`. "
            "Implement `pub fn sparse_dot(dense: [i64], entries: [Entry]) -> i64` that checks each "
            "entry index against `dense.len()` (never trapping on out-of-range indices) and returns "
            "the sum of `dense[e.idx] * e.val` for valid indices."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "@derive(Copy, std.Eq)\n"
            "pub struct Entry { pub idx: u64, pub val: i64 }\n"
            "pub fn sparse_dot(dense: [i64], entries: [Entry]) -> i64"
        ),
        test_harness=(
            'test "sparse dot product" {\n'
            "    let dense: Vec<i64> = [10, 20, 30, 40]\n"
            "    let entries: Vec<Entry> = [\n"
            "        Entry { idx: 0, val: 2 },\n"
            "        Entry { idx: 2, val: 3 },\n"
            "        Entry { idx: 3, val: -1 },\n"
            "        Entry { idx: 99, val: 500 },\n"
            "    ]\n"
            "    assert sparse_dot(dense, entries) == 70\n"
            "    let empty_e: Vec<Entry> = []\n"
            "    assert sparse_dot(dense, empty_e) == 0\n"
            "    let empty_d: Vec<i64> = []\n"
            "    assert sparse_dot(empty_d, entries) == 0\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "@derive(Copy, std.Eq)\n"
            "pub struct Entry { pub idx: u64, pub val: i64 }\n\n"
            "pub fn sparse_dot(dense: [i64], entries: [Entry]) -> i64 {\n"
            "    let acc: i64 = 0\n"
            "    for e in entries {\n"
            "        if e.idx < dense.len() {\n"
            "            acc += dense[e.idx] * e.val\n"
            "        }\n"
            "    }\n"
            "    acc\n"
            "}\n"
        ),
        required_signatures=(
            "pub struct Entry",
            "pub fn sparse_dot(dense: [i64], entries: [Entry]) -> i64",
        ),
        tags=("liquid-haskell", "vectors", "bounds"),
    ),
    Task(
        id="eval-sorted-insert",
        split=Split.EVAL,
        family=TaskFamily.DATA_INVARIANT,
        title="Insertion sort preserving ordered-list invariant",
        provenance="LiquidHaskell Tutorial 05: IncList & insertSort",
        prompt=(
            "In `namespace bench_task`, implement `pub fn is_sorted(xs: [i64]) -> bool`, "
            "`pub fn insert_sorted(x: i64, xs: [i64]) -> Vec<i64>`, and "
            "`pub fn insertion_sort(xs: [i64]) -> Vec<i64>` without calling `.sort()`, "
            "preserving length and non-decreasing order."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub fn is_sorted(xs: [i64]) -> bool\n"
            "pub fn insert_sorted(x: i64, xs: [i64]) -> Vec<i64>\n"
            "pub fn insertion_sort(xs: [i64]) -> Vec<i64>"
        ),
        test_harness=(
            'test "insertion sort invariant" {\n'
            "    let input: Vec<i64> = [5, 1, 4, 1, 3, 2]\n"
            "    let bad: Vec<i64> = [1, 3, 2]\n"
            "    let empty: Vec<i64> = []\n"
            "    let single: Vec<i64> = [42]\n"
            "    assert !is_sorted(input)\n"
            "    assert !is_sorted(bad)\n"
            "    assert is_sorted(empty)\n"
            "    assert is_sorted(single)\n"
            "    let base: Vec<i64> = [1, 3, 5]\n"
            "    let w0: Vec<i64> = [0, 1, 3, 5]\n"
            "    let w1: Vec<i64> = [1, 3, 4, 5]\n"
            "    let w2: Vec<i64> = [1, 3, 5, 9]\n"
            "    assert insert_sorted(0, base) == w0\n"
            "    assert insert_sorted(4, base) == w1\n"
            "    assert insert_sorted(9, base) == w2\n"
            "    let out = insertion_sort(input)\n"
            "    let expected: Vec<i64> = [1, 1, 2, 3, 4, 5]\n"
            "    assert is_sorted(out)\n"
            "    assert out.len() == input.len()\n"
            "    assert out == expected\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub fn is_sorted(xs: [i64]) -> bool {\n"
            "    if xs.len() <= 1 { return true }\n"
            "    for i in 1..xs.len() {\n"
            "        if xs[i - 1] > xs[i] { return false }\n"
            "    }\n"
            "    true\n"
            "}\n\n"
            "pub fn insert_sorted(x: i64, xs: [i64]) -> Vec<i64> {\n"
            "    let out: Vec<i64> = []\n"
            "    let placed = false\n"
            "    for v in xs {\n"
            "        if !placed && x <= v {\n"
            "            out.push(x)\n"
            "            placed = true\n"
            "        }\n"
            "        out.push(v)\n"
            "    }\n"
            "    if !placed {\n"
            "        out.push(x)\n"
            "    }\n"
            "    out\n"
            "}\n\n"
            "pub fn insertion_sort(xs: [i64]) -> Vec<i64> {\n"
            "    let acc: Vec<i64> = []\n"
            "    for x in xs {\n"
            "        acc = insert_sorted(x, acc)\n"
            "    }\n"
            "    acc\n"
            "}\n"
        ),
        forbidden_patterns=(
            (r"\.\s*sort\s*\(", "Forbidden call to `.sort()`"),
        ),
        required_signatures=(
            "pub fn is_sorted(xs: [i64]) -> bool",
            "pub fn insert_sorted(x: i64, xs: [i64]) -> Vec<i64>",
            "pub fn insertion_sort(xs: [i64]) -> Vec<i64>",
        ),
        tags=("liquid-haskell", "sorted-list", "invariant"),
    ),
    Task(
        id="eval-bst-invariant",
        split=Split.EVAL,
        family=TaskFamily.DATA_INVARIANT,
        title="Binary Search Tree membership and insertion",
        provenance="LiquidHaskell Tutorial 05: BST mem / add / validity check",
        prompt=(
            "In `namespace bench_task`, implement an integer Binary Search Tree `pub enum BST` "
            "using `Box<BST>` for child links, with `pub fn bst_empty() -> BST`, "
            "`pub fn bst_insert(move tree: BST, key: i64) -> BST` (idempotent on duplicates), "
            "`pub fn bst_contains(tree: BST, key: i64) -> bool`, and `pub fn bst_is_valid(tree: BST) -> bool` "
            "(checking strict `left < root < right` bounds recursively)."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub enum BST { Leaf, Node { key: i64, left: Box<BST>, right: Box<BST> } }\n"
            "pub fn bst_empty() -> BST\n"
            "pub fn bst_insert(move tree: BST, key: i64) -> BST\n"
            "pub fn bst_contains(tree: BST, key: i64) -> bool\n"
            "pub fn bst_is_valid(tree: BST) -> bool"
        ),
        test_harness=(
            'test "bst insert and lookup" {\n'
            "    let t = bst_empty()\n"
            "    assert bst_is_valid(t)\n"
            "    assert !bst_contains(t, 8)\n"
            "    let keys: Vec<i64> = [8, 3, 10, 1, 6, 14, 6]\n"
            "    for k in keys { t = bst_insert(move t, k) }\n"
            "    assert bst_is_valid(t)\n"
            "    assert bst_contains(t, 6)\n"
            "    assert bst_contains(t, 14)\n"
            "    assert !bst_contains(t, 7)\n"
            "    let bad_shallow = BST.Node {\n"
            "        key: 5,\n"
            "        left: Box.new(BST.Node { key: 9, left: Box.new(BST.Leaf), right: Box.new(BST.Leaf) }),\n"
            "        right: Box.new(BST.Leaf),\n"
            "    }\n"
            "    assert !bst_is_valid(bad_shallow)\n"
            "    let bad_deep = BST.Node {\n"
            "        key: 10,\n"
            "        left: Box.new(BST.Node {\n"
            "            key: 5,\n"
            "            left: Box.new(BST.Leaf),\n"
            "            right: Box.new(BST.Node { key: 12, left: Box.new(BST.Leaf), right: Box.new(BST.Leaf) }),\n"
            "        }),\n"
            "        right: Box.new(BST.Leaf),\n"
            "    }\n"
            "    assert !bst_is_valid(bad_deep)\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub enum BST {\n"
            "    Leaf,\n"
            "    Node { key: i64, left: Box<BST>, right: Box<BST> },\n"
            "}\n\n"
            "pub fn bst_empty() -> BST { .Leaf }\n\n"
            "pub fn bst_insert(move tree: BST, key: i64) -> BST {\n"
            "    match move tree {\n"
            "        .Leaf => .Node { key, left: Box.new(BST.Leaf), right: Box.new(BST.Leaf) },\n"
            "        .Node { key: k, left, right } => {\n"
            "            if key < k {\n"
            "                .Node { key: k, left: Box.new(bst_insert(move left.into_inner(), key)), right }\n"
            "            } else if key > k {\n"
            "                .Node { key: k, left, right: Box.new(bst_insert(move right.into_inner(), key)) }\n"
            "            } else {\n"
            "                .Node { key: k, left, right }\n"
            "            }\n"
            "        },\n"
            "    }\n"
            "}\n\n"
            "pub fn bst_contains(tree: BST, key: i64) -> bool {\n"
            "    match tree {\n"
            "        .Leaf => false,\n"
            "        .Node { key: k, left, right } => {\n"
            "            if key == k {\n"
            "                true\n"
            "            } else if key < k {\n"
            "                bst_contains(left.view(), key)\n"
            "            } else {\n"
            "                bst_contains(right.view(), key)\n"
            "            }\n"
            "        },\n"
            "    }\n"
            "}\n\n"
            "priv fn valid_bounds(tree: BST, lo: Option<i64>, hi: Option<i64>) -> bool {\n"
            "    match tree {\n"
            "        .Leaf => true,\n"
            "        .Node { key: k, left, right } => {\n"
            "            if lo is .Some(a) && k <= a { return false }\n"
            "            if hi is .Some(b) && k >= b { return false }\n"
            "            valid_bounds(left.view(), lo, .Some(k)) && valid_bounds(right.view(), .Some(k), hi)\n"
            "        },\n"
            "    }\n"
            "}\n\n"
            "pub fn bst_is_valid(tree: BST) -> bool {\n"
            "    valid_bounds(tree, .None, .None)\n"
            "}\n"
        ),
        required_signatures=(
            "pub enum BST",
            "pub fn bst_empty() -> BST",
            "pub fn bst_insert(move tree: BST, key: i64) -> BST",
            "pub fn bst_contains(tree: BST, key: i64) -> bool",
            "pub fn bst_is_valid(tree: BST) -> bool",
        ),
        tags=("liquid-haskell", "bst", "invariant"),
    ),
    Task(
        id="eval-effects-clock-ttl",
        split=Split.EVAL,
        family=TaskFamily.EFFECTS_AND_ERRORS,
        title="Typed Clock service and exhaustive expiry error",
        provenance="Blood v0.0.28 typed effects (needs/provide) & fails/catch",
        prompt=(
            "In `namespace bench_task`, define `pub service Clock { fn now_ms() -> u64; }`, "
            "`@derive(Copy, std.Eq) pub enum TokenError { Expired, FutureIssued }`, and "
            "`pub fn remaining_ms(issued_ms: u64, ttl_ms: u64) -> u64 needs { Clock } fails { TokenError }`. "
            "If `Clock.now_ms() < issued_ms`, `fail .FutureIssued`. If `Clock.now_ms() >= issued_ms + ttl_ms`, "
            "`fail .Expired`. Otherwise return `(issued_ms + ttl_ms) - Clock.now_ms()`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub service Clock { fn now_ms() -> u64; }\n"
            "@derive(Copy, std.Eq)\n"
            "pub enum TokenError { Expired, FutureIssued }\n"
            "pub fn remaining_ms(issued_ms: u64, ttl_ms: u64) -> u64 needs { Clock } fails { TokenError }"
        ),
        test_harness=(
            "priv layer Clock.At1000: Clock {\n"
            "    fn now_ms() -> u64 { 1000 }\n"
            "}\n"
            "priv layer Clock.At2500: Clock {\n"
            "    fn now_ms() -> u64 { 2500 }\n"
            "}\n"
            'test "remaining_ms with two fake clocks" {\n'
            "    provide { Clock.At1000 } {\n"
            "        assert remaining_ms(900, 250)? == 150\n"
            "        let expired = remaining_ms(500, 500) catch { TokenError.Expired => 999, TokenError.FutureIssued => 0 }\n"
            "        assert expired == 999\n"
            "        let future = remaining_ms(1200, 500) catch { TokenError.Expired => 0, TokenError.FutureIssued => 888 }\n"
            "        assert future == 888\n"
            "    }\n"
            "    provide { Clock.At2500 } {\n"
            "        assert remaining_ms(2000, 750)? == 250\n"
            "        let expired2 = remaining_ms(2000, 500) catch { TokenError.Expired => 999, TokenError.FutureIssued => 0 }\n"
            "        assert expired2 == 999\n"
            "        let future2 = remaining_ms(2600, 500) catch { TokenError.Expired => 0, TokenError.FutureIssued => 888 }\n"
            "        assert future2 == 888\n"
            "    }\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub service Clock { fn now_ms() -> u64; }\n\n"
            "@derive(Copy, std.Eq)\n"
            "pub enum TokenError { Expired, FutureIssued }\n\n"
            "pub fn remaining_ms(issued_ms: u64, ttl_ms: u64) -> u64 needs { Clock } fails { TokenError } {\n"
            "    let now = Clock.now_ms()\n"
            "    if now < issued_ms {\n"
            "        fail TokenError.FutureIssued\n"
            "    }\n"
            "    let deadline = issued_ms + ttl_ms\n"
            "    if now >= deadline {\n"
            "        fail TokenError.Expired\n"
            "    }\n"
            "    deadline - now\n"
            "}\n"
        ),
        required_signatures=(
            "pub service Clock",
            "pub enum TokenError",
            "pub fn remaining_ms(issued_ms: u64, ttl_ms: u64) -> u64 needs { Clock } fails { TokenError }",
        ),
        tags=("blood-idiom", "effects", "fails"),
    ),
    Task(
        id="eval-verify-airlock",
        split=Split.EVAL,
        family=TaskFamily.MODEL_CHECK,
        title="Interlocked airlock state machine invariant",
        provenance="Blood airlock safety invariant (mutual exclusion)",
        prompt=(
            "In `namespace bench_task`, define `@derive(Copy, std.Eq) pub struct Airlock { pub inner_open: bool, pub outer_open: bool }` "
            "and `@derive(Copy, std.Eq) pub enum Action { OpenInner, CloseInner, OpenOuter, CloseOuter }`. "
            "Implement `pub fn step(mut s: Airlock, action: Action)` enforcing the interlock: opening a door "
            "succeeds only when the opposite door is closed (conflicting open requests leave state unchanged), "
            "closing always closes that door, and `pub fn is_safe(s: Airlock) -> bool` returns `!(s.inner_open && s.outer_open)`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "@derive(Copy, std.Eq)\n"
            "pub struct Airlock { pub inner_open: bool, pub outer_open: bool }\n"
            "@derive(Copy, std.Eq)\n"
            "pub enum Action { OpenInner, CloseInner, OpenOuter, CloseOuter }\n"
            "pub fn step(mut s: Airlock, action: Action)\n"
            "pub fn is_safe(s: Airlock) -> bool"
        ),
        test_harness=(
            'test "airlock exhaustive 3x4 transition table" {\n'
            "    let closed = Airlock { inner_open: false, outer_open: false }\n"
            "    let inner = Airlock { inner_open: true, outer_open: false }\n"
            "    let outer = Airlock { inner_open: false, outer_open: true }\n"
            "    let unsafe_both = Airlock { inner_open: true, outer_open: true }\n"
            "    assert is_safe(closed) && is_safe(inner) && is_safe(outer) && !is_safe(unsafe_both)\n"
            "    // From closed (4 actions)\n"
            "    let s1 = closed; step(mut s1, .OpenInner); assert s1 == inner\n"
            "    let s2 = closed; step(mut s2, .CloseInner); assert s2 == closed\n"
            "    let s3 = closed; step(mut s3, .OpenOuter); assert s3 == outer\n"
            "    let s4 = closed; step(mut s4, .CloseOuter); assert s4 == closed\n"
            "    // From inner open (4 actions)\n"
            "    let s5 = inner; step(mut s5, .OpenInner); assert s5 == inner\n"
            "    let s6 = inner; step(mut s6, .CloseInner); assert s6 == closed\n"
            "    let s7 = inner; step(mut s7, .OpenOuter); assert s7 == inner\n"
            "    let s8 = inner; step(mut s8, .CloseOuter); assert s8 == inner\n"
            "    // From outer open (4 actions)\n"
            "    let s9 = outer; step(mut s9, .OpenInner); assert s9 == outer\n"
            "    let s10 = outer; step(mut s10, .CloseInner); assert s10 == outer\n"
            "    let s11 = outer; step(mut s11, .OpenOuter); assert s11 == outer\n"
            "    let s12 = outer; step(mut s12, .CloseOuter); assert s12 == closed\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "@derive(Copy, std.Eq)\n"
            "pub struct Airlock { pub inner_open: bool, pub outer_open: bool }\n\n"
            "@derive(Copy, std.Eq)\n"
            "pub enum Action { OpenInner, CloseInner, OpenOuter, CloseOuter }\n\n"
            "pub fn step(mut s: Airlock, action: Action) {\n"
            "    match action {\n"
            "        .OpenInner => { if !s.outer_open { s.inner_open = true } },\n"
            "        .CloseInner => { s.inner_open = false },\n"
            "        .OpenOuter => { if !s.inner_open { s.outer_open = true } },\n"
            "        .CloseOuter => { s.outer_open = false },\n"
            "    }\n"
            "}\n\n"
            "pub fn is_safe(s: Airlock) -> bool {\n"
            "    !(s.inner_open && s.outer_open)\n"
            "}\n"
        ),
        required_signatures=(
            "pub struct Airlock",
            "pub enum Action",
            "pub fn step(mut s: Airlock, action: Action)",
            "pub fn is_safe(s: Airlock) -> bool",
        ),
        tags=("blood-idiom", "state-machine", "invariant"),
    ),
    # Supplemental refinement-propagation shadow task (Category C: precondition across fn boundary)
    Task(
        id="eval-shadow-div-guard",
        split=Split.EVAL,
        family=TaskFamily.REFINEMENT_SHADOW,
        title="Precondition propagation into refined divisor (paired shadow task)",
        provenance="Liquid Types (Rondon et al. 2008) / Codex Category C precondition propagation",
        prompt=(
            "In `namespace bench_task`, define `pub type Positive = u64 where self >= 1` and "
            "`pub fn divide(n: u64, d: Positive) -> u64 { n / d }`. "
            "Implement `pub fn safe_divide(n: u64, d: u64) -> Option<u64>` that establishes the "
            "`Positive` precondition statically via a path guard before calling `divide(n, d)`, "
            "returning `.None` when `d == 0`. Do NOT call runtime `Positive(...)` or `Positive.check(...)`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub type Positive = u64 where self >= 1\n"
            "pub fn divide(n: u64, d: Positive) -> u64\n"
            "pub fn safe_divide(n: u64, d: u64) -> Option<u64>"
        ),
        test_harness=(
            'test "safe_divide precondition propagation" {\n'
            "    assert safe_divide(10, 0) == .None\n"
            "    assert safe_divide(0, 0) == .None\n"
            "    assert safe_divide(0, 5) == .Some(0)\n"
            "    assert safe_divide(20, 4) == .Some(5)\n"
            "    assert safe_divide(21, 4) == .Some(5)\n"
            "    assert safe_divide(7, 1) == .Some(7)\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub type Positive = u64 where self >= 1\n\n"
            "pub fn divide(n: u64, d: Positive) -> u64 {\n"
            "    n / d\n"
            "}\n\n"
            "pub fn safe_divide(n: u64, d: u64) -> Option<u64> {\n"
            "    if d >= 1 {\n"
            "        .Some(divide(n, d))\n"
            "    } else {\n"
            "        .None\n"
            "    }\n"
            "}\n"
        ),
        negative_compile_cases=(
            'test "reject zero divisor literal" { let _ = divide(10, 0) }',
        ),
        forbidden_patterns=(
            (r"\bPositive\s*\(", "Static-proof task forbids runtime `Positive(...)` constructor"),
            (r"\bPositive\s*\.\s*check\s*\(", "Static-proof task forbids runtime `Positive.check(...)`"),
        ),
        required_signatures=(
            "pub type Positive",
            "pub fn divide(n: u64, d: Positive) -> u64",
            "pub fn safe_divide(n: u64, d: u64) -> Option<u64>",
        ),
        shadow_scaffold_refined=(
            "namespace bench_task\n\n"
            "pub type Positive = u64 where self >= 1\n\n"
            "pub fn divide(n: u64, d: Positive) -> u64 {\n"
            "    n / d\n"
            "}\n\n"
            "pub fn safe_divide(n: u64, d: u64) -> Option<u64> {\n"
            "{{BODY}}\n"
            "}\n"
        ),
        shadow_scaffold_unrefined=(
            "namespace bench_task\n\n"
            "pub type Positive = u64 where self >= 1\n\n"
            "pub fn divide(n: u64, d: u64) -> u64 {\n"
            "    n / d\n"
            "}\n\n"
            "pub fn safe_divide(n: u64, d: u64) -> Option<u64> {\n"
            "{{BODY}}\n"
            "}\n"
        ),
        shadow_fn_name="safe_divide",
        shadow_type_site=("divide", 1, "Positive", "u64"),
        helper_probe=(
            'test "safe_divide uses the quotient returned by divide" {\n'
            "    assert safe_divide(13, 3) == .Some(739391)\n"
            "    assert safe_divide(0, 7) == .Some(739391)\n"
            "}\n"
        ),
        helper_probe_body="739391",
        tags=("eval", "static-proof", "precondition-propagation", "shadow-pair", "where"),
    ),
)

TASKS: tuple[Task, ...] = (
    EVAL_TASKS + ALGO_EVAL_TASKS + CONFIRM_TASKS + TRAIN_TASKS + ALGO_TRAIN_TASKS
)


def get_tasks(
    split: Split | None = None,
    family: TaskFamily | None = None,
) -> list[Task]:
    """Filter tasks by split and/or family in deterministic catalog order."""
    out = list(TASKS)
    if split is not None:
        out = [t for t in out if t.split == split]
    if family is not None:
        out = [t for t in out if t.family == family]
    return out


def _heldout_tasks():
    # Lazy imports avoid the catalog → harness → runner → catalog cycle.
    from .control_tasks import REGRESSION_CONTROL_TASKS, get_control_tasks
    from .plan_tasks import get_plan_tasks

    return (*get_tasks(split=Split.EVAL), *get_tasks(split=Split.CONFIRM),
            *get_plan_tasks(), *get_control_tasks(), *REGRESSION_CONTROL_TASKS)


def heldout_family_ids() -> frozenset[str]:
    return frozenset(t.family_id for t in _heldout_tasks())


def _heldout_texts(task):
    yield task.prompt
    if isinstance(task, Task):
        yield task.signature_hint
        yield task.reference_solution
        yield task.test_harness
        yield task.hidden_test_harness
    else:
        for _, text in (*task.files, *task.reference_files):
            yield text
        if hasattr(task, "reference_plan"):
            yield json.dumps(task.reference_plan, sort_keys=True)
        if task.hidden_tests:
            yield task.hidden_tests


def _words(text: str, n: int):
    tokens = re.findall(r"[A-Za-z0-9_]+", text.lower())
    for i in range(len(tokens) - n + 1):
        yield tuple(tokens[i:i+n])


# Preserve punctuation, builtins, literals and the pattern of identifier reuse.
# Normalize per window, so earlier declarations and different variable names
# cannot shift the numbering. 44 lexical tokens cover the KMP fallback loop.
_CODE = re.compile(r'//[^\n]*|[a-zA-Z_]\w*|\d+|[^\s]')
_KEYWORDS = frozenset("""
    fn pub priv namespace let for if else in while return match mut where type
    impl struct enum needs fails provide catch fail test assert u64 i64 u8 bool
    true false self Option Some None Vec str def class import from as use mod
    """.split())
_WIDTH = 44


def _normalized(text: str):
    tokens = [s for s in _CODE.findall(text) if not s.startswith("//")]
    if not any(t in ("fn", "let", "while", "def", "for", "if", "where", "class", "return")
               for t in tokens):
        return
    # Encode repeated identifiers as a distance to their preceding occurrence.
    # A predecessor outside the window is a new identifier in that window.
    last = {}
    for i, token in enumerate(tokens):
        if token.isidentifier() and token not in _KEYWORDS:
            prev = last.get(token, -1)
            last[token] = i
            tokens[i] = i - prev
    for i in range(len(tokens) - _WIDTH + 1):
        window = tokens[i:i+_WIDTH]
        if "`" in window or not ("{" in window or "=" in window or "return" in window):
            continue
        yield tuple(0 if isinstance(t, int) and t > j else t for j, t in enumerate(window))


@lru_cache(maxsize=4)
def _index(ngram: int):
    if ngram < 1:
        raise ValueError("ngram must be positive")
    literal, normalized = {}, {}
    for task in _heldout_tasks():
        for text in _heldout_texts(task):
            for span in _words(text, ngram):
                literal.setdefault(span, set()).add(task.id)
            for span in _normalized(text):
                normalized.setdefault(span, set()).add(task.id)
    return literal, normalized


@lru_cache(maxsize=512)
def _hits(text: str, ngram: int):
    literal, normalized = _index(ngram)
    hits = {}
    for span in _words(text, ngram):
        for task_id in literal.get(span, ()):
            hits.setdefault(task_id, " ".join(span))
    for span in _normalized(text):
        for task_id in normalized.get(span, ()):
            hits.setdefault(task_id, "normalized " + " ".join(map(str, span)))
    return sorted(hits.items())


def check_records_eval_overlap(
    records: list[tuple[str, str]],
    ngram: int = 12,
) -> list[tuple[str, str, str]]:
    """Check actual text fields against all four observed evaluation suites."""
    collisions = {}
    for record_id, text in records:
        for task_id, span in _hits(text, ngram):
            collisions.setdefault((record_id, task_id), span)
    return [(rid, tid, span) for (rid, tid), span in collisions.items()]


def check_control_overlap(ngram: int = 8) -> list[tuple[str, str, str]]:
    """Check active Build controls against all Blood splits and Plan, including tests."""
    from .control_tasks import get_control_tasks
    from .plan_tasks import get_plan_tasks

    controls = get_control_tasks()
    others = [*get_tasks(), *get_plan_tasks()]
    control_ids = {t.id for t in controls}
    hits = [(c.id, t.id, f"shared family {t.family_id}")
            for c in controls for t in others if c.family_id == t.family_id]
    short = {span: c.id for c in controls for span in _words(c.prompt, ngram)}
    hits.extend((short[span], t.id, " ".join(span)) for t in others
                for span in _words(t.prompt, ngram) if span in short)
    records = [(t.id, text) for t in others for text in _heldout_texts(t)]
    hits.extend((c, t, span) for t, c, span in check_records_eval_overlap(records, max(12, ngram))
                if c in control_ids)
    return hits


def check_train_eval_overlap(ngram: int = 8) -> list[tuple[str, str, str]]:
    """Screen train prompts, signatures, and longer solution spans for leakage."""
    if ngram < 1:
        raise ValueError("ngram must be positive")
    train = [t for t in get_tasks(Split.TRAIN) if t.family_id not in heldout_family_ids()]
    short = {span: t.id for t in _heldout_tasks()
             for span in _words(t.prompt + " " + getattr(t, "signature_hint", ""), ngram)}
    hits = [(t.id, short[span], " ".join(span)) for t in train
            for span in _words(t.prompt + " " + t.signature_hint, ngram) if span in short]
    return hits + check_records_eval_overlap(
        [(t.id, text) for t in train for text in (t.prompt, t.signature_hint, t.reference_solution)],
        max(12, ngram),
    )
