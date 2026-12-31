"""Disjoint Split.TRAIN task catalog for Blood v0.0.28 PEFT / KL distillation.

Every task here is compiler-verified via `uv run blood-bench verify-refs` and
checked for zero 8-token overlap against Split.EVAL via `check-overlap`.
"""

from __future__ import annotations

from .schema import Split, Task, TaskFamily

TRAIN_TASKS: tuple[Task, ...] = (
    # ------------------------------------------------------------------
    # SCALAR_REFINEMENT (6 tasks)
    # ------------------------------------------------------------------
    Task(
        id="train-hour-period",
        split=Split.TRAIN,
        family=TaskFamily.SCALAR_REFINEMENT,
        title="Bounded Hour24 and time-of-day label",
        provenance="Disjoint scalar refinement training task",
        prompt=(
            "In `namespace bench_task`, define `pub type Hour24 = u8 where self <= 23`. "
            "Implement `pub fn period(h: Hour24) -> str` returning \"night\" (0..5), "
            "\"morning\" (6..11), \"afternoon\" (12..17), or \"evening\" (18..23)."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub type Hour24 = u8 where self <= 23\n"
            "pub fn period(h: Hour24) -> str"
        ),
        test_harness=(
            'test "hour period" {\n'
            '    assert period(0) == "night"\n'
            '    assert period(9) == "morning"\n'
            '    assert period(14) == "afternoon"\n'
            '    assert period(23) == "evening"\n'
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub type Hour24 = u8 where self <= 23\n\n"
            "pub fn period(h: Hour24) -> str {\n"
            '    if h <= 5 { "night" }\n'
            '    else if h <= 11 { "morning" }\n'
            '    else if h <= 17 { "afternoon" }\n'
            '    else { "evening" }\n'
            "}\n"
        ),
        negative_compile_cases=(
            'test "reject hour 24" { let _ = period(24) }',
        ),
        tags=("train", "scalar", "where"),
    ),
    Task(
        id="train-port-kind",
        split=Split.TRAIN,
        family=TaskFamily.SCALAR_REFINEMENT,
        title="Refined TCP Port classification",
        provenance="Disjoint scalar refinement training task",
        prompt=(
            "In `namespace bench_task`, define `pub type TcpPort = u16 where self >= 1`. "
            "Implement `pub fn port_band(p: TcpPort) -> str` returning \"well-known\" (1..1023), "
            "\"registered\" (1024..49151), or \"ephemeral\" (49152..65535)."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub type TcpPort = u16 where self >= 1\n"
            "pub fn port_band(p: TcpPort) -> str"
        ),
        test_harness=(
            'test "port band" {\n'
            '    assert port_band(443) == "well-known"\n'
            '    assert port_band(8080) == "registered"\n'
            '    assert port_band(60000) == "ephemeral"\n'
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub type TcpPort = u16 where self >= 1\n\n"
            "pub fn port_band(p: TcpPort) -> str {\n"
            '    if p <= 1023 { "well-known" }\n'
            '    else if p <= 49151 { "registered" }\n'
            '    else { "ephemeral" }\n'
            "}\n"
        ),
        negative_compile_cases=(
            'test "reject port 0" { let _ = port_band(0) }',
        ),
        tags=("train", "scalar", "where"),
    ),
    Task(
        id="train-weekday-match",
        split=Split.TRAIN,
        family=TaskFamily.SCALAR_REFINEMENT,
        title="Exhaustive Weekday refinement match",
        provenance="Disjoint scalar exhaustive-match training task",
        prompt=(
            "In `namespace bench_task`, define `pub type Weekday = u8 where self >= 1 && self <= 7`. "
            "Implement `pub fn day_code(d: Weekday) -> str` returning \"Mon\"..\"Sun\" via exhaustive "
            "`match` without a wildcard arm, and `pub fn is_weekend(d: Weekday) -> bool`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub type Weekday = u8 where self >= 1 && self <= 7\n"
            "pub fn day_code(d: Weekday) -> str\n"
            "pub fn is_weekend(d: Weekday) -> bool"
        ),
        test_harness=(
            'test "weekday mapping" {\n'
            '    assert day_code(1) == "Mon"\n'
            '    assert day_code(5) == "Fri"\n'
            '    assert day_code(7) == "Sun"\n'
            "    assert !is_weekend(5)\n"
            "    assert is_weekend(6)\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub type Weekday = u8 where self >= 1 && self <= 7\n\n"
            "pub fn day_code(d: Weekday) -> str {\n"
            "    match d {\n"
            '        1 => "Mon",\n'
            '        2 => "Tue",\n'
            '        3 => "Wed",\n'
            '        4 => "Thu",\n'
            '        5 => "Fri",\n'
            '        6 => "Sat",\n'
            '        7 => "Sun",\n'
            "    }\n"
            "}\n\n"
            "pub fn is_weekend(d: Weekday) -> bool {\n"
            "    d >= 6\n"
            "}\n"
        ),
        negative_compile_cases=(
            'test "reject day 0" { let _ = day_code(0) }',
            'test "reject day 8" { let _ = day_code(8) }',
        ),
        tags=("train", "exhaustive-match", "where"),
    ),
    Task(
        id="train-celsius-kelvin",
        split=Split.TRAIN,
        family=TaskFamily.SCALAR_REFINEMENT,
        title="Checked Kelvin temperature conversion",
        provenance="Disjoint refinement .check() training task",
        prompt=(
            "In `namespace bench_task`, define `pub type Kelvin = i64 where self >= 0`. "
            "Implement `pub fn to_kelvin(celsius: i64) -> Option<Kelvin>` using `Kelvin.check(celsius + 273)` "
            "and `pub fn to_celsius(k: Kelvin) -> i64` returning `k - 273`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub type Kelvin = i64 where self >= 0\n"
            "pub fn to_kelvin(celsius: i64) -> Option<Kelvin>\n"
            "pub fn to_celsius(k: Kelvin) -> i64"
        ),
        test_harness=(
            'test "kelvin conversions" {\n'
            "    assert to_celsius(0) == -273\n"
            "    assert to_celsius(300) == 27\n"
            "    if to_kelvin(-300) is .None {} else { assert false }\n"
            "    if to_kelvin(27) is .Some(k) { assert k == 300 } else { assert false }\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub type Kelvin = i64 where self >= 0\n\n"
            "pub fn to_kelvin(celsius: i64) -> Option<Kelvin> {\n"
            "    Kelvin.check(celsius + 273)\n"
            "}\n\n"
            "pub fn to_celsius(k: Kelvin) -> i64 {\n"
            "    k - 273\n"
            "}\n"
        ),
        negative_compile_cases=(
            'test "reject negative kelvin" { let _ = to_celsius(-1) }',
        ),
        tags=("train", "scalar", "check"),
    ),
    Task(
        id="train-grade-curve",
        split=Split.TRAIN,
        family=TaskFamily.SCALAR_REFINEMENT,
        title="Refined exam Grade curving and banding",
        provenance="Disjoint bounded-grade refinement training task",
        prompt=(
            "In `namespace bench_task`, define `pub type Grade = u8 where self <= 100`. "
            "Implement `pub fn curve_grade(g: Grade, bonus: u8) -> Grade` capping `g + bonus` at 100, "
            "and `pub fn letter_grade(g: Grade) -> str` returning \"A\" (>=90), \"B\" (>=80), \"C\" (>=70), \"D\" (>=60), or \"F\"."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub type Grade = u8 where self <= 100\n"
            "pub fn curve_grade(g: Grade, bonus: u8) -> Grade\n"
            "pub fn letter_grade(g: Grade) -> str"
        ),
        test_harness=(
            'test "grade curve basic" {\n'
            "    assert curve_grade(85, 10) == 95\n"
            "    assert curve_grade(95, 20) == 100\n"
            '    assert letter_grade(92) == "A"\n'
            '    assert letter_grade(74) == "C"\n'
            '    assert letter_grade(50) == "F"\n'
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub type Grade = u8 where self <= 100\n\n"
            "pub fn curve_grade(g: Grade, bonus: u8) -> Grade {\n"
            "    let sum: u64 = g.to_u64() + bonus.to_u64()\n"
            "    if sum >= 100 {\n"
            "        100\n"
            "    } else {\n"
            "        Grade(sum.to_u8())\n"
            "    }\n"
            "}\n\n"
            "pub fn letter_grade(g: Grade) -> str {\n"
            '    if g >= 90 { "A" }\n'
            '    else if g >= 80 { "B" }\n'
            '    else if g >= 70 { "C" }\n'
            '    else if g >= 60 { "D" }\n'
            '    else { "F" }\n'
            "}\n"
        ),
        negative_compile_cases=(
            'test "reject grade 101" { let _ = letter_grade(101) }',
        ),
        tags=("train", "scalar", "where"),
    ),
    Task(
        id="train-dice-opposite",
        split=Split.TRAIN,
        family=TaskFamily.SCALAR_REFINEMENT,
        title="Six-sided die refinement and opposite face",
        provenance="Disjoint bounded-die refinement training task",
        prompt=(
            "In `namespace bench_task`, define `pub type Die6 = u8 where self >= 1 && self <= 6`. "
            "Implement `pub fn opposite_face(d: Die6) -> Die6` returning `7 - d`, "
            "and `pub fn is_high_roll(d: Die6) -> bool` returning `d >= 4`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub type Die6 = u8 where self >= 1 && self <= 6\n"
            "pub fn opposite_face(d: Die6) -> Die6\n"
            "pub fn is_high_roll(d: Die6) -> bool"
        ),
        test_harness=(
            'test "die opposite face" {\n'
            "    assert opposite_face(1) == 6\n"
            "    assert opposite_face(4) == 3\n"
            "    assert !is_high_roll(3)\n"
            "    assert is_high_roll(4)\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub type Die6 = u8 where self >= 1 && self <= 6\n\n"
            "pub fn opposite_face(d: Die6) -> Die6 {\n"
            "    Die6(7 - d)\n"
            "}\n\n"
            "pub fn is_high_roll(d: Die6) -> bool {\n"
            "    d >= 4\n"
            "}\n"
        ),
        negative_compile_cases=(
            'test "reject die 0" { let _ = opposite_face(0) }',
            'test "reject die 7" { let _ = opposite_face(7) }',
        ),
        tags=("train", "scalar", "where"),
    ),
    # ------------------------------------------------------------------
    # COLLECTION_BOUNDS (5 tasks)
    # ------------------------------------------------------------------
    Task(
        id="train-abs-sum",
        split=Split.TRAIN,
        family=TaskFamily.COLLECTION_BOUNDS,
        title="Non-negative absolute sum over slice",
        provenance="LiquidHaskell Bounding Vectors: absoluteSum (disjoint train task)",
        prompt=(
            "In `namespace bench_task`, define `pub type NonNeg = i64 where self >= 0`. "
            "Implement `pub fn abs_sum(xs: [i64]) -> NonNeg` summing absolute values."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub type NonNeg = i64 where self >= 0\n"
            "pub fn abs_sum(xs: [i64]) -> NonNeg"
        ),
        test_harness=(
            'test "abs_sum basic" {\n'
            "    let v: Vec<i64> = [-3, 4, -2, 0]\n"
            "    assert abs_sum(v) == 9\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub type NonNeg = i64 where self >= 0\n\n"
            "pub fn abs_sum(xs: [i64]) -> NonNeg {\n"
            "    let acc: i64 = 0\n"
            "    for x in xs {\n"
            "        if x < 0 { acc += -x } else { acc += x }\n"
            "    }\n"
            "    NonNeg(acc)\n"
            "}\n"
        ),
        tags=("train", "liquid-haskell", "bounds"),
    ),
    Task(
        id="train-prefix-sums",
        split=Split.TRAIN,
        family=TaskFamily.COLLECTION_BOUNDS,
        title="Running prefix sums over integer slice",
        provenance="Disjoint Vec/slice training task",
        prompt=(
            "In `namespace bench_task`, implement `pub fn prefix_sums(xs: [i64]) -> Vec<i64>` "
            "returning a vector of the same length where element `i` is the sum of `xs[0..=i]`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub fn prefix_sums(xs: [i64]) -> Vec<i64>"
        ),
        test_harness=(
            'test "prefix sums basic" {\n'
            "    let v: Vec<i64> = [2, -1, 5, 3]\n"
            "    let want: Vec<i64> = [2, 1, 6, 9]\n"
            "    assert prefix_sums(v) == want\n"
            "    let empty: Vec<i64> = []\n"
            "    assert prefix_sums(empty).is_empty()\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub fn prefix_sums(xs: [i64]) -> Vec<i64> {\n"
            "    let out = Vec.with_capacity<i64>(xs.len())\n"
            "    let running: i64 = 0\n"
            "    for x in xs {\n"
            "        running += x\n"
            "        out.push(running)\n"
            "    }\n"
            "    out\n"
            "}\n"
        ),
        tags=("train", "vec", "bounds"),
    ),
    Task(
        id="train-window-max",
        split=Split.TRAIN,
        family=TaskFamily.COLLECTION_BOUNDS,
        title="Bounds-checked slice window maximum",
        provenance="Disjoint slice-bounds Option training task",
        prompt=(
            "In `namespace bench_task`, implement `pub fn window_max(xs: [i64], start: u64, end: u64) -> Option<i64>`. "
            "If `start >= end` or `end > xs.len()`, return `.None`. Otherwise return `.Some(max)` over `xs[start..end]`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub fn window_max(xs: [i64], start: u64, end: u64) -> Option<i64>"
        ),
        test_harness=(
            'test "window max basic" {\n'
            "    let v: Vec<i64> = [4, -2, 9, 3, 7]\n"
            "    assert window_max(v, 1, 4) == .Some(9)\n"
            "    assert window_max(v, 3, 3) == .None\n"
            "    assert window_max(v, 2, 10) == .None\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub fn window_max(xs: [i64], start: u64, end: u64) -> Option<i64> {\n"
            "    if start >= end || end > xs.len() {\n"
            "        return .None\n"
            "    }\n"
            "    let best = xs[start]\n"
            "    for i in (start + 1)..end {\n"
            "        if xs[i] > best {\n"
            "            best = xs[i]\n"
            "        }\n"
            "    }\n"
            "    .Some(best)\n"
            "}\n"
        ),
        tags=("train", "slice", "option"),
    ),
    Task(
        id="train-tag-counts",
        split=Split.TRAIN,
        family=TaskFamily.COLLECTION_BOUNDS,
        title="Frequency map over string slice",
        provenance="Disjoint Map<str, u64> idiom training task",
        prompt=(
            "In `namespace bench_task`, implement `pub fn count_tags(tags: [str]) -> Map<str, u64>` "
            "counting occurrences of each string in `tags` using `Map.new<str, u64>()`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub fn count_tags(tags: [str]) -> Map<str, u64>"
        ),
        test_harness=(
            'test "count tags basic" {\n'
            '    let tags: Vec<str> = ["a", "b", "a", "c", "a", "b"]\n'
            "    let m = count_tags(tags)\n"
            '    assert m.lookup("a") == .Some(3)\n'
            '    assert m.lookup("b") == .Some(2)\n'
            '    assert m.lookup("c") == .Some(1)\n'
            '    assert m.lookup("z") == .None\n'
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub fn count_tags(tags: [str]) -> Map<str, u64> {\n"
            "    let counts = Map.new<str, u64>()\n"
            "    for tag in tags {\n"
            "        let prev = counts.lookup(tag) ?? 0\n"
            "        counts.insert(tag.clone(), prev + 1)\n"
            "    }\n"
            "    counts\n"
            "}\n"
        ),
        tags=("train", "map", "idiom"),
    ),
    Task(
        id="train-unique-ordered",
        split=Split.TRAIN,
        family=TaskFamily.COLLECTION_BOUNDS,
        title="Order-preserving deduplication with Set",
        provenance="Disjoint Set<i64> idiom training task",
        prompt=(
            "In `namespace bench_task`, implement `pub fn unique_ordered(xs: [i64]) -> Vec<i64>` "
            "returning the distinct values from `xs` in first-seen order using `Set.new<i64>()`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub fn unique_ordered(xs: [i64]) -> Vec<i64>"
        ),
        test_harness=(
            'test "unique ordered basic" {\n'
            "    let v: Vec<i64> = [4, 2, 4, 9, 2, 1, 9]\n"
            "    let want: Vec<i64> = [4, 2, 9, 1]\n"
            "    assert unique_ordered(v) == want\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub fn unique_ordered(xs: [i64]) -> Vec<i64> {\n"
            "    let seen = Set.new<i64>()\n"
            "    let out: Vec<i64> = []\n"
            "    for x in xs {\n"
            "        if seen.insert(x) {\n"
            "            out.push(x)\n"
            "        }\n"
            "    }\n"
            "    out\n"
            "}\n"
        ),
        tags=("train", "set", "idiom"),
    ),
    # ------------------------------------------------------------------
    # DATA_INVARIANT (5 tasks)
    # ------------------------------------------------------------------
    Task(
        id="train-bounded-queue",
        split=Split.TRAIN,
        family=TaskFamily.DATA_INVARIANT,
        title="Fixed-capacity FIFO queue invariant",
        provenance="Disjoint data-invariant training task",
        prompt=(
            "In `namespace bench_task`, define `pub type PosCap = u64 where self >= 1` and "
            "`pub struct BoundedQueue { cap: PosCap, items: Vec<i64> }`. "
            "Implement `pub fn queue_new(cap: PosCap) -> BoundedQueue`, "
            "`pub fn enqueue(mut q: BoundedQueue, x: i64) -> bool`, and "
            "`pub fn dequeue(mut q: BoundedQueue) -> Option<i64>` maintaining `q.items.len() <= q.cap`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub type PosCap = u64 where self >= 1\n"
            "pub struct BoundedQueue { cap: PosCap, items: Vec<i64> }\n"
            "pub fn queue_new(cap: PosCap) -> BoundedQueue\n"
            "pub fn enqueue(mut q: BoundedQueue, x: i64) -> bool\n"
            "pub fn dequeue(mut q: BoundedQueue) -> Option<i64>"
        ),
        test_harness=(
            'test "bounded queue" {\n'
            "    let q = queue_new(2)\n"
            "    assert enqueue(mut q, 10)\n"
            "    assert enqueue(mut q, 20)\n"
            "    assert !enqueue(mut q, 30)\n"
            "    assert dequeue(mut q) == .Some(10)\n"
            "    assert enqueue(mut q, 30)\n"
            "    assert dequeue(mut q) == .Some(20)\n"
            "    assert dequeue(mut q) == .Some(30)\n"
            "    assert dequeue(mut q) == .None\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub type PosCap = u64 where self >= 1\n"
            "pub struct BoundedQueue { cap: PosCap, items: Vec<i64> }\n\n"
            "pub fn queue_new(cap: PosCap) -> BoundedQueue {\n"
            "    BoundedQueue { cap, items: [] }\n"
            "}\n\n"
            "pub fn enqueue(mut q: BoundedQueue, x: i64) -> bool {\n"
            "    if q.items.len() >= q.cap { return false }\n"
            "    q.items.push(x)\n"
            "    true\n"
            "}\n\n"
            "pub fn dequeue(mut q: BoundedQueue) -> Option<i64> {\n"
            "    if q.items.is_empty() { return .None }\n"
            "    let head = q.items[0]\n"
            "    let rest: Vec<i64> = []\n"
            "    for i in 1..q.items.len() {\n"
            "        rest.push(q.items[i])\n"
            "    }\n"
            "    q.items = rest\n"
            "    .Some(head)\n"
            "}\n"
        ),
        negative_compile_cases=(
            'test "reject zero cap" { let _ = queue_new(0) }',
        ),
        tags=("train", "invariant"),
    ),
    Task(
        id="train-boxed-stack",
        split=Split.TRAIN,
        family=TaskFamily.DATA_INVARIANT,
        title="Boxed recursive integer stack",
        provenance="Disjoint Box<T> + match move ownership training task",
        prompt=(
            "In `namespace bench_task`, define `pub enum Stack { Nil, Cons { head: i64, tail: Box<Stack> } }`. "
            "Implement `pub fn stack_empty() -> Stack`, `pub fn stack_push(move s: Stack, val: i64) -> Stack`, "
            "`pub fn stack_peek(s: Stack) -> Option<i64>`, and `pub fn stack_len(s: Stack) -> u64`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub enum Stack { Nil, Cons { head: i64, tail: Box<Stack> } }\n"
            "pub fn stack_empty() -> Stack\n"
            "pub fn stack_push(move s: Stack, val: i64) -> Stack\n"
            "pub fn stack_peek(s: Stack) -> Option<i64>\n"
            "pub fn stack_len(s: Stack) -> u64"
        ),
        test_harness=(
            'test "boxed stack basic" {\n'
            "    let s = stack_empty()\n"
            "    assert stack_peek(s) == .None\n"
            "    assert stack_len(s) == 0\n"
            "    s = stack_push(move s, 10)\n"
            "    s = stack_push(move s, 25)\n"
            "    assert stack_peek(s) == .Some(25)\n"
            "    assert stack_len(s) == 2\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub enum Stack {\n"
            "    Nil,\n"
            "    Cons { head: i64, tail: Box<Stack> },\n"
            "}\n\n"
            "pub fn stack_empty() -> Stack { .Nil }\n\n"
            "pub fn stack_push(move s: Stack, val: i64) -> Stack {\n"
            "    .Cons { head: val, tail: Box.new(move s) }\n"
            "}\n\n"
            "pub fn stack_peek(s: Stack) -> Option<i64> {\n"
            "    match s {\n"
            "        .Nil => .None,\n"
            "        .Cons { head, tail: _ } => .Some(head),\n"
            "    }\n"
            "}\n\n"
            "pub fn stack_len(s: Stack) -> u64 {\n"
            "    match s {\n"
            "        .Nil => 0,\n"
            "        .Cons { head: _, tail } => 1 + stack_len(tail.view()),\n"
            "    }\n"
            "}\n"
        ),
        tags=("train", "box", "ownership"),
    ),
    Task(
        id="train-ordered-span",
        split=Split.TRAIN,
        family=TaskFamily.DATA_INVARIANT,
        title="Ordered integer Span invariant",
        provenance="Disjoint struct invariant & .to_u64() conversion task",
        prompt=(
            "Declare `Span` in `bench_task` with `Copy` and `std.Eq` (`pub lo: i64, pub hi: i64`). "
            "Implement `pub fn span_new(a: i64, b: i64) -> Span` normalizing so `lo <= hi`, "
            "`pub fn span_contains(s: Span, x: i64) -> bool`, and `pub fn span_width(s: Span) -> u64`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "@derive(std.Eq, Copy)\n"
            "pub struct Span { pub lo: i64, pub hi: i64 }\n"
            "pub fn span_new(a: i64, b: i64) -> Span\n"
            "pub fn span_contains(s: Span, x: i64) -> bool\n"
            "pub fn span_width(s: Span) -> u64"
        ),
        test_harness=(
            'test "ordered span basic" {\n'
            "    let s = span_new(10, -4)\n"
            "    assert s.lo == -4 && s.hi == 10\n"
            "    assert span_contains(s, 0)\n"
            "    assert !span_contains(s, 11)\n"
            "    assert span_width(s) == 14\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "@derive(Copy, std.Eq)\n"
            "pub struct Span { pub lo: i64, pub hi: i64 }\n\n"
            "pub fn span_new(a: i64, b: i64) -> Span {\n"
            "    if a <= b {\n"
            "        Span { lo: a, hi: b }\n"
            "    } else {\n"
            "        Span { lo: b, hi: a }\n"
            "    }\n"
            "}\n\n"
            "pub fn span_contains(s: Span, x: i64) -> bool {\n"
            "    x >= s.lo && x <= s.hi\n"
            "}\n\n"
            "pub fn span_width(s: Span) -> u64 {\n"
            "    (s.hi - s.lo).to_u64()\n"
            "}\n"
        ),
        tags=("train", "struct", "conversion"),
    ),
    Task(
        id="train-run-length",
        split=Split.TRAIN,
        family=TaskFamily.DATA_INVARIANT,
        title="Run-length encoding with positive counts",
        provenance="Disjoint struct + Vec invariant training task",
        prompt=(
            "Declare `Run` in `bench_task` with `Copy` and `std.Eq` (`pub val: i64, pub count: u64`). "
            "Implement `pub fn rle_encode(xs: [i64]) -> Vec<Run>` grouping adjacent equal integers, "
            "and `pub fn rle_total(runs: [Run]) -> u64` summing all `count` fields."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "@derive(std.Eq, Copy)\n"
            "pub struct Run { pub val: i64, pub count: u64 }\n"
            "pub fn rle_encode(xs: [i64]) -> Vec<Run>\n"
            "pub fn rle_total(runs: [Run]) -> u64"
        ),
        test_harness=(
            'test "rle basic" {\n'
            "    let v: Vec<i64> = [7, 7, 7, 2, 5, 5]\n"
            "    let runs = rle_encode(v)\n"
            "    assert runs.len() == 3\n"
            "    assert runs[0] == Run { val: 7, count: 3 }\n"
            "    assert runs[1] == Run { val: 2, count: 1 }\n"
            "    assert runs[2] == Run { val: 5, count: 2 }\n"
            "    assert rle_total(runs) == 6\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "@derive(Copy, std.Eq)\n"
            "pub struct Run { pub val: i64, pub count: u64 }\n\n"
            "pub fn rle_encode(xs: [i64]) -> Vec<Run> {\n"
            "    let out: Vec<Run> = []\n"
            "    if xs.is_empty() { return out }\n"
            "    let cur = xs[0]\n"
            "    let n: u64 = 1\n"
            "    for i in 1..xs.len() {\n"
            "        if xs[i] == cur {\n"
            "            n += 1\n"
            "        } else {\n"
            "            out.push(Run { val: cur, count: n })\n"
            "            cur = xs[i]\n"
            "            n = 1\n"
            "        }\n"
            "    }\n"
            "    out.push(Run { val: cur, count: n })\n"
            "    out\n"
            "}\n\n"
            "pub fn rle_total(runs: [Run]) -> u64 {\n"
            "    let total: u64 = 0\n"
            "    for r in runs { total += r.count }\n"
            "    total\n"
            "}\n"
        ),
        tags=("train", "vec", "invariant"),
    ),
    Task(
        id="train-ring-counter",
        split=Split.TRAIN,
        family=TaskFamily.DATA_INVARIANT,
        title="Modular ring counter with mut call-site passing",
        provenance="Disjoint mut-parameter & call-site training task",
        prompt=(
            "In `namespace bench_task`, define `pub type Modulus = u64 where self >= 1` and "
            "`@derive(Copy, std.Eq) pub struct RingCounter { pub value: u64, pub modulus: Modulus }`. "
            "Implement `pub fn counter_tick(mut c: RingCounter)` incrementing `c.value` modulo `c.modulus`, "
            "and `pub fn counter_advance(mut c: RingCounter, steps: u64)` calling `counter_tick(mut c)` `steps` times."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub type Modulus = u64 where self >= 1\n"
            "@derive(Copy, std.Eq)\n"
            "pub struct RingCounter { pub value: u64, pub modulus: Modulus }\n"
            "pub fn counter_tick(mut c: RingCounter)\n"
            "pub fn counter_advance(mut c: RingCounter, steps: u64)"
        ),
        test_harness=(
            'test "ring counter basic" {\n'
            "    let c = RingCounter { value: 0, modulus: 3 }\n"
            "    counter_advance(mut c, 5)\n"
            "    assert c.value == 2\n"
            "    counter_tick(mut c)\n"
            "    assert c.value == 0\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub type Modulus = u64 where self >= 1\n\n"
            "@derive(Copy, std.Eq)\n"
            "pub struct RingCounter { pub value: u64, pub modulus: Modulus }\n\n"
            "pub fn counter_tick(mut c: RingCounter) {\n"
            "    c.value = (c.value + 1) % c.modulus\n"
            "}\n\n"
            "pub fn counter_advance(mut c: RingCounter, steps: u64) {\n"
            "    for _ in 0..steps {\n"
            "        counter_tick(mut c)\n"
            "    }\n"
            "}\n"
        ),
        negative_compile_cases=(
            'test "reject zero modulus" { let _ = RingCounter { value: 0, modulus: 0 } }',
        ),
        tags=("train", "mut", "where"),
    ),
    # ------------------------------------------------------------------
    # EFFECTS_AND_ERRORS (3 tasks)
    # ------------------------------------------------------------------
    Task(
        id="train-quota-service",
        split=Split.TRAIN,
        family=TaskFamily.EFFECTS_AND_ERRORS,
        title="Typed Quota service with exhaustive debit errors",
        provenance="Disjoint needs/provide & fails/catch training task",
        prompt=(
            "In `namespace bench_task`, define `pub service Quota { fn available() -> u64; }`, "
            "`@derive(Copy, std.Eq) pub enum QuotaError { ZeroCost, Insufficient }`, and "
            "`pub fn check_debit(cost: u64) -> u64 needs { Quota } fails { QuotaError }`. "
            "Fail `.ZeroCost` when `cost == 0`, fail `.Insufficient` when `cost > Quota.available()`, "
            "otherwise return `Quota.available() - cost`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub service Quota { fn available() -> u64; }\n"
            "@derive(Copy, std.Eq)\n"
            "pub enum QuotaError { ZeroCost, Insufficient }\n"
            "pub fn check_debit(cost: u64) -> u64 needs { Quota } fails { QuotaError }"
        ),
        test_harness=(
            "priv layer Quota.Fixed50: Quota {\n"
            "    fn available() -> u64 { 50 }\n"
            "}\n"
            'test "quota debit basic" {\n'
            "    provide { Quota.Fixed50 } {\n"
            "        assert check_debit(20)? == 30\n"
            "        let z = check_debit(0) catch { QuotaError.ZeroCost => 111, QuotaError.Insufficient => 0 }\n"
            "        assert z == 111\n"
            "        let over = check_debit(80) catch { QuotaError.ZeroCost => 0, QuotaError.Insufficient => 222 }\n"
            "        assert over == 222\n"
            "    }\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub service Quota { fn available() -> u64; }\n\n"
            "@derive(Copy, std.Eq)\n"
            "pub enum QuotaError { ZeroCost, Insufficient }\n\n"
            "pub fn check_debit(cost: u64) -> u64 needs { Quota } fails { QuotaError } {\n"
            "    if cost == 0 {\n"
            "        fail QuotaError.ZeroCost\n"
            "    }\n"
            "    let avail = Quota.available()\n"
            "    if cost > avail {\n"
            "        fail QuotaError.Insufficient\n"
            "    }\n"
            "    avail - cost\n"
            "}\n"
        ),
        tags=("train", "effects", "fails"),
    ),
    Task(
        id="train-env-timeout",
        split=Split.TRAIN,
        family=TaskFamily.EFFECTS_AND_ERRORS,
        title="Service-backed config timeout parser",
        provenance="Disjoint service + std.num.parse_u64 error mapping task",
        prompt=(
            "In `namespace bench_task`, define `pub service Settings { fn get_var(name: str) -> Option<str>; }`, "
            "`@derive(Copy, std.Eq) pub enum SettingError { Missing, Invalid }`, and "
            "`pub fn read_timeout(name: str) -> u64 needs { Settings } fails { SettingError }`. "
            "Fail `.Missing` if absent, parse with `std.num.parse_u64`, and map parse errors or `0` to `.Invalid`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub service Settings { fn get_var(name: str) -> Option<str>; }\n"
            "@derive(Copy, std.Eq)\n"
            "pub enum SettingError { Missing, Invalid }\n"
            "pub fn read_timeout(name: str) -> u64 needs { Settings } fails { SettingError }"
        ),
        test_harness=(
            "priv layer Settings.Mock: Settings {\n"
            "    fn get_var(name: str) -> Option<str> {\n"
            "        match name {\n"
            '            "GOOD" => .Some("250"),\n'
            '            "ZERO" => .Some("0"),\n'
            '            "BAD" => .Some("xyz"),\n'
            "            _ => .None,\n"
            "        }\n"
            "    }\n"
            "}\n"
            'test "read timeout basic" {\n'
            "    provide { Settings.Mock } {\n"
            '        assert read_timeout("GOOD")? == 250\n'
            '        let m = read_timeout("NONE") catch { SettingError.Missing => 1, SettingError.Invalid => 2 }\n'
            "        assert m == 1\n"
            '        let b = read_timeout("BAD") catch { SettingError.Missing => 1, SettingError.Invalid => 2 }\n'
            "        assert b == 2\n"
            '        let z = read_timeout("ZERO") catch { SettingError.Missing => 1, SettingError.Invalid => 2 }\n'
            "        assert z == 2\n"
            "    }\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub service Settings { fn get_var(name: str) -> Option<str>; }\n\n"
            "@derive(Copy, std.Eq)\n"
            "pub enum SettingError { Missing, Invalid }\n\n"
            "pub fn read_timeout(name: str) -> u64 needs { Settings } fails { SettingError } {\n"
            "    let .Some(raw) = Settings.get_var(name) else {\n"
            "        fail SettingError.Missing\n"
            "    }\n"
            "    let parsed = std.num.parse_u64(raw) catch {\n"
            "        std.Malformed { .. } => fail SettingError.Invalid,\n"
            "        std.Overflow { .. } => fail SettingError.Invalid,\n"
            "    }\n"
            "    if parsed == 0 {\n"
            "        fail SettingError.Invalid\n"
            "    }\n"
            "    parsed\n"
            "}\n"
        ),
        tags=("train", "effects", "parse"),
    ),
    Task(
        id="train-sum-csv-u64",
        split=Split.TRAIN,
        family=TaskFamily.EFFECTS_AND_ERRORS,
        title="Checked CSV unsigned integer sum",
        provenance="Disjoint str.split + trim + fails error-handling task",
        prompt=(
            "Declare error enum `CsvError { BadNumber }` (`Copy` + `std.Eq`) in `bench_task` "
            "and implement `pub fn sum_csv_u64(raw: str) -> u64 fails { CsvError }` splitting `raw` by \",\", "
            "trimming each piece, parsing with `std.num.parse_u64`, and failing `.BadNumber` on any invalid item. "
            "Return `0` if `raw.trim().is_empty()`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "@derive(std.Eq, Copy)\n"
            "pub enum CsvError { BadNumber }\n"
            "pub fn sum_csv_u64(raw: str) -> u64 fails { CsvError }"
        ),
        test_harness=(
            'test "sum csv u64 basic" {\n'
            '    assert sum_csv_u64("10, 20, 5")? == 35\n'
            '    assert sum_csv_u64("   ")? == 0\n'
            '    let bad = sum_csv_u64("10, nope") catch { CsvError.BadNumber => 999 }\n'
            "    assert bad == 999\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "@derive(Copy, std.Eq)\n"
            "pub enum CsvError { BadNumber }\n\n"
            "pub fn sum_csv_u64(raw: str) -> u64 fails { CsvError } {\n"
            "    let trimmed = raw.trim()\n"
            "    if trimmed.is_empty() { return 0 }\n"
            "    let total: u64 = 0\n"
            '    for part in trimmed.split(",") {\n'
            "        let n = std.num.parse_u64(part.trim()) catch {\n"
            "            std.Malformed { .. } => fail CsvError.BadNumber,\n"
            "            std.Overflow { .. } => fail CsvError.BadNumber,\n"
            "        }\n"
            "        total += n\n"
            "    }\n"
            "    total\n"
            "}\n"
        ),
        tags=("train", "str", "fails"),
    ),
    # ------------------------------------------------------------------
    # MODEL_CHECK (1 task)
    # ------------------------------------------------------------------
    Task(
        id="train-traffic-light",
        split=Split.TRAIN,
        family=TaskFamily.MODEL_CHECK,
        title="Safe four-phase traffic intersection controller",
        provenance="Disjoint state-machine safety invariant training task",
        prompt=(
            "Under `bench_task`, declare `Copy` + `std.Eq` types `Light` (`Red`, `Green`, `Yellow`) and "
            "`Intersection` (`pub ns: Light, pub ew: Light`). "
            "Implement `pub fn next_phase(mut x: Intersection)` cycling `(Green,Red) -> (Yellow,Red) -> (Red,Green) -> (Red,Yellow) -> (Green,Red)` "
            "(resetting any unsafe state to `(Red, Red)`), and `pub fn intersection_safe(x: Intersection) -> bool` "
            "returning true iff at least one direction is `.Red`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "@derive(std.Eq, Copy)\n"
            "pub enum Light { Red, Green, Yellow }\n"
            "@derive(std.Eq, Copy)\n"
            "pub struct Intersection { pub ns: Light, pub ew: Light }\n"
            "pub fn next_phase(mut x: Intersection)\n"
            "pub fn intersection_safe(x: Intersection) -> bool"
        ),
        test_harness=(
            'test "traffic intersection safety" {\n'
            "    let x = Intersection { ns: .Green, ew: .Red }\n"
            "    for _ in 0..8 {\n"
            "        assert intersection_safe(x)\n"
            "        next_phase(mut x)\n"
            "    }\n"
            "    assert x == Intersection { ns: .Green, ew: .Red }\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "@derive(Copy, std.Eq)\n"
            "pub enum Light { Red, Green, Yellow }\n\n"
            "@derive(Copy, std.Eq)\n"
            "pub struct Intersection { pub ns: Light, pub ew: Light }\n\n"
            "pub fn next_phase(mut x: Intersection) {\n"
            "    if x.ns == .Green && x.ew == .Red {\n"
            "        x.ns = .Yellow\n"
            "    } else if x.ns == .Yellow && x.ew == .Red {\n"
            "        x.ns = .Red\n"
            "        x.ew = .Green\n"
            "    } else if x.ns == .Red && x.ew == .Green {\n"
            "        x.ew = .Yellow\n"
            "    } else if x.ns == .Red && x.ew == .Yellow {\n"
            "        x.ns = .Green\n"
            "        x.ew = .Red\n"
            "    } else {\n"
            "        x.ns = .Red\n"
            "        x.ew = .Red\n"
            "    }\n"
            "}\n\n"
            "pub fn intersection_safe(x: Intersection) -> bool {\n"
            "    x.ns == .Red || x.ew == .Red\n"
            "}\n"
        ),
        tags=("train", "state-machine", "invariant"),
    ),
)
