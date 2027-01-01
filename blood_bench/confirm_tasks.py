"""Development-observed 8-task confirmation split (`Split.CONFIRM`) for blood-bench.
Covers:
  - 2 refinement-authoring tasks (model must author the `where` predicate from English)
  - 2 static-proof return-refinement tasks (forbidding runtime `T(x)` / `.check`,
    and wired with paired refined vs. unrefined scaffolds for shadow grading)
  - 1 recoverable `.check` input-validation task
  - 1 bounded collection / ring-buffer invariant task
  - 1 typed effects + exhaustive error-handling task (tested with multiple layers)
  - 1 exhaustively checked finite-state machine task
"""

from __future__ import annotations

from .schema import Split, Task, TaskFamily

CONFIRM_TASKS: tuple[Task, ...] = (
    # 1. Author a refinement from English (unprivileged TCP port)
    Task(
        id="confirm-author-port-range",
        split=Split.CONFIRM,
        family=TaskFamily.SCALAR_REFINEMENT,
        title="Author unprivileged TCP port refinement from specification",
        provenance="blood-bench v0.1 confirmation split: refinement authoring",
        prompt=(
            "In `namespace bench_task`, author a refined type `pub type UserPort` over `u64` "
            "representing valid unprivileged TCP ports from 1024 through 65535 inclusive. "
            "Implement `pub fn port_next(p: UserPort) -> u64` returning `p + 1` if `p < 65535` else `1024`, "
            "and `pub fn is_ephemeral(p: UserPort) -> bool` returning `true` when `p >= 49152`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "// Author `pub type UserPort = ...` with the required `where` predicate\n"
            "pub fn port_next(p: UserPort) -> u64\n"
            "pub fn is_ephemeral(p: UserPort) -> bool"
        ),
        test_harness=(
            'test "user port refinement and helpers" {\n'
            "    assert port_next(1024) == 1025\n"
            "    assert port_next(8080) == 8081\n"
            "    assert port_next(65535) == 1024\n"
            "    assert !is_ephemeral(1024)\n"
            "    assert !is_ephemeral(49151)\n"
            "    assert is_ephemeral(49152)\n"
            "    assert is_ephemeral(65535)\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub type UserPort = u64 where self >= 1024 && self <= 65535\n\n"
            "pub fn port_next(p: UserPort) -> u64 {\n"
            "    if p < 65535 { p + 1 } else { 1024 }\n"
            "}\n\n"
            "pub fn is_ephemeral(p: UserPort) -> bool {\n"
            "    p >= 49152\n"
            "}\n"
        ),
        negative_compile_cases=(
            'test "reject privileged port 1023" { let _ = port_next(1023) }',
            'test "reject out-of-range port 65536" { let _ = port_next(65536) }',
        ),
        required_signatures=(
            "pub type UserPort",
            "pub fn port_next(p: UserPort) -> u64",
            "pub fn is_ephemeral(p: UserPort) -> bool",
        ),
        tags=("confirm", "author-refinement", "where"),
    ),
    # 2. Author a refinement from English (bounded sampling stride)
    Task(
        id="confirm-author-stride-step",
        split=Split.CONFIRM,
        family=TaskFamily.SCALAR_REFINEMENT,
        title="Author bounded sampling stride refinement from specification",
        provenance="blood-bench v0.1 confirmation split: refinement authoring",
        prompt=(
            "In `namespace bench_task`, author a refined type `pub type Stride` over `u64` "
            "allowing only step sizes from 1 through 64 inclusive. "
            "Implement `pub fn sample_count(total: u64, step: Stride) -> u64` returning the number "
            "of indices `0, step, 2*step, ...` strictly less than `total` (returning `0` when `total == 0`)."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "// Author `pub type Stride = ...` with the required `where` predicate\n"
            "pub fn sample_count(total: u64, step: Stride) -> u64"
        ),
        test_harness=(
            'test "stride sample count" {\n'
            "    assert sample_count(0, 1) == 0\n"
            "    assert sample_count(1, 1) == 1\n"
            "    assert sample_count(10, 1) == 10\n"
            "    assert sample_count(10, 3) == 4\n"
            "    assert sample_count(9, 3) == 3\n"
            "    assert sample_count(128, 64) == 2\n"
            "    assert sample_count(129, 64) == 3\n"
            "}\n"
        ),
        hidden_test_harness=(
            'test "stride at the unsigned limit" {\n'
            "    assert sample_count(std.u64.MAX, 2) == 9223372036854775808\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub type Stride = u64 where self >= 1 && self <= 64\n\n"
            "pub fn sample_count(total: u64, step: Stride) -> u64 {\n"
            "    if total == 0 { return 0 }\n"
            "    ((total - 1) / step) + 1\n"
            "}\n"
        ),
        negative_compile_cases=(
            'test "reject zero stride" { let _ = sample_count(10, 0) }',
            'test "reject stride 65" { let _ = sample_count(10, 65) }',
        ),
        required_signatures=(
            "pub type Stride",
            "pub fn sample_count(total: u64, step: Stride) -> u64",
        ),
        tags=("confirm", "author-refinement", "where"),
    ),
    # 3. Static-proof return refinement via guards (+ paired refined/unrefined shadow scaffold)
    Task(
        id="confirm-guard-slot-cap",
        split=Split.CONFIRM,
        family=TaskFamily.REFINEMENT_SHADOW,
        title="Statically proved slot cap (paired refined/unrefined shadow task)",
        provenance="blood-bench v0.1 confirmation split: static path-guard proof",
        prompt=(
            "In `namespace bench_task`, define `pub type Slot = u64 where self <= 31`. "
            "Implement `pub fn cap_slot(x: u64) -> Slot` returning `x` when `x <= 31` and `31` otherwise. "
            "Prove the return refinement statically using path guards (`if`/`else`)—do NOT call "
            "runtime constructors `Slot(...)` or `Slot.check(...)`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub type Slot = u64 where self <= 31\n"
            "pub fn cap_slot(x: u64) -> Slot"
        ),
        test_harness=(
            'test "cap_slot boundaries" {\n'
            "    assert cap_slot(0) == 0\n"
            "    assert cap_slot(1) == 1\n"
            "    assert cap_slot(30) == 30\n"
            "    assert cap_slot(31) == 31\n"
            "    assert cap_slot(32) == 31\n"
            "    assert cap_slot(9999) == 31\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub type Slot = u64 where self <= 31\n\n"
            "pub fn cap_slot(x: u64) -> Slot {\n"
            "    if x <= 31 { x } else { 31 }\n"
            "}\n"
        ),
        negative_compile_cases=(
            'test "reject slot literal 32" { let s: Slot = 32; let _ = s }',
        ),
        forbidden_patterns=(
            (r"\bSlot\s*\(", "Static-proof task forbids runtime `Slot(...)` constructor"),
            (r"\bSlot\s*\.\s*check\s*\(", "Static-proof task forbids runtime `Slot.check(...)`"),
        ),
        required_signatures=(
            "pub type Slot",
            "pub fn cap_slot(x: u64) -> Slot",
        ),
        shadow_scaffold_refined=(
            "namespace bench_task\n\n"
            "pub type Slot = u64 where self <= 31\n\n"
            "pub fn cap_slot(x: u64) -> Slot {\n"
            "{{BODY}}\n"
            "}\n"
        ),
        shadow_scaffold_unrefined=(
            "namespace bench_task\n\n"
            "pub type Slot = u64 where self <= 31\n\n"
            "pub fn cap_slot(x: u64) -> u64 {\n"
            "{{BODY}}\n"
            "}\n"
        ),
        shadow_fn_name="cap_slot",
        shadow_type_site=("cap_slot", None, "Slot", "u64"),
        hidden_test_harness='test "slot interior" { assert cap_slot(2) == 2 }\n',
        tags=("confirm", "static-proof", "shadow-pair", "where"),
    ),
    # 4. Static-proof signed interval clamp (+ paired refined/unrefined shadow scaffold)
    Task(
        id="confirm-guard-temp-band",
        split=Split.CONFIRM,
        family=TaskFamily.REFINEMENT_SHADOW,
        title="Statically proved signed temperature band clamp",
        provenance="blood-bench v0.1 confirmation split: static interval proof",
        prompt=(
            "In `namespace bench_task`, define `pub type Band = i64 where self >= -20 && self <= 40`. "
            "Implement `pub fn clamp_band(t: i64) -> Band` clamping below `-20` to `-20` and above `40` to `40`. "
            "Prove the return refinement statically using path guards—do NOT call runtime `Band(...)` or `Band.check(...)`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub type Band = i64 where self >= -20 && self <= 40\n"
            "pub fn clamp_band(t: i64) -> Band"
        ),
        test_harness=(
            'test "clamp_band boundaries" {\n'
            "    assert clamp_band(-100) == -20\n"
            "    assert clamp_band(-21) == -20\n"
            "    assert clamp_band(-20) == -20\n"
            "    assert clamp_band(0) == 0\n"
            "    assert clamp_band(40) == 40\n"
            "    assert clamp_band(41) == 40\n"
            "    assert clamp_band(500) == 40\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub type Band = i64 where self >= -20 && self <= 40\n\n"
            "pub fn clamp_band(t: i64) -> Band {\n"
            "    if t < -20 {\n"
            "        -20\n"
            "    } else if t > 40 {\n"
            "        40\n"
            "    } else {\n"
            "        t\n"
            "    }\n"
            "}\n"
        ),
        negative_compile_cases=(
            'test "reject band literal -21" { let b: Band = -21; let _ = b }',
            'test "reject band literal 41" { let b: Band = 41; let _ = b }',
        ),
        forbidden_patterns=(
            (r"\bBand\s*\(", "Static-proof task forbids runtime `Band(...)` constructor"),
            (r"\bBand\s*\.\s*check\s*\(", "Static-proof task forbids runtime `Band.check(...)`"),
        ),
        required_signatures=(
            "pub type Band",
            "pub fn clamp_band(t: i64) -> Band",
        ),
        shadow_scaffold_refined=(
            "namespace bench_task\n\n"
            "pub type Band = i64 where self >= -20 && self <= 40\n\n"
            "pub fn clamp_band(t: i64) -> Band {\n"
            "{{BODY}}\n"
            "}\n"
        ),
        shadow_scaffold_unrefined=(
            "namespace bench_task\n\n"
            "pub type Band = i64 where self >= -20 && self <= 40\n\n"
            "pub fn clamp_band(t: i64) -> i64 {\n"
            "{{BODY}}\n"
            "}\n"
        ),
        shadow_fn_name="clamp_band",
        shadow_type_site=("clamp_band", None, "Band", "i64"),
        tags=("confirm", "static-proof", "shadow-pair", "where"),
    ),
    # 5. Recoverable runtime validation via .check and Option
    Task(
        id="confirm-check-rate-limit",
        split=Split.CONFIRM,
        family=TaskFamily.SCALAR_REFINEMENT,
        title="Recoverable Rate validation with .check and Option",
        provenance="blood-bench v0.1 confirmation split: recoverable runtime check",
        prompt=(
            "In `namespace bench_task`, define `pub type Rate = u64 where self >= 1 && self <= 1000`. "
            "Implement `pub fn parse_rate(raw: u64) -> Option<Rate>` using `Rate.check(raw)`, "
            "and `pub fn burst_budget(raw: u64, secs: u64, fallback: Rate) -> u64` returning "
            "`(parse_rate(raw) ?? fallback) * secs` (never trapping on invalid `raw`)."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub type Rate = u64 where self >= 1 && self <= 1000\n"
            "pub fn parse_rate(raw: u64) -> Option<Rate>\n"
            "pub fn burst_budget(raw: u64, secs: u64, fallback: Rate) -> u64"
        ),
        test_harness=(
            'test "rate check and budget" {\n'
            "    assert match parse_rate(0) { .None => true, .Some(_) => false }\n"
            "    assert match parse_rate(1001) { .None => true, .Some(_) => false }\n"
            "    assert match parse_rate(1) { .Some(v) => { let n: u64 = v; n == 1 }, .None => false }\n"
            "    assert match parse_rate(1000) { .Some(v) => { let n: u64 = v; n == 1000 }, .None => false }\n"
            "    assert burst_budget(25, 4, 10) == 100\n"
            "    assert burst_budget(0, 4, 10) == 40\n"
            "    assert burst_budget(5000, 3, 7) == 21\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub type Rate = u64 where self >= 1 && self <= 1000\n\n"
            "pub fn parse_rate(raw: u64) -> Option<Rate> {\n"
            "    Rate.check(raw)\n"
            "}\n\n"
            "pub fn burst_budget(raw: u64, secs: u64, fallback: Rate) -> u64 {\n"
            "    let eff = parse_rate(raw) ?? fallback\n"
            "    eff * secs\n"
            "}\n"
        ),
        negative_compile_cases=(
            'test "reject zero fallback rate" { let _ = burst_budget(10, 2, 0) }',
            'test "reject 1001 fallback rate" { let _ = burst_budget(10, 2, 1001) }',
        ),
        required_signatures=(
            "pub type Rate",
            "pub fn parse_rate(raw: u64) -> Option<Rate>",
            "pub fn burst_budget(raw: u64, secs: u64, fallback: Rate) -> u64",
        ),
        tags=("confirm", "runtime-check", "option", "where"),
    ),
    # 6. Bounded collection invariant (overwrite-oldest bounded window)
    Task(
        id="confirm-bounded-window",
        split=Split.CONFIRM,
        family=TaskFamily.COLLECTION_BOUNDS,
        title="Bounded sliding window preserving capacity invariant",
        provenance="blood-bench v0.1 confirmation split: bounded collection invariant",
        prompt=(
            "In `namespace bench_task`, define `pub type WinCap = u64 where self >= 1` and "
            "`pub struct Window { pub cap: WinCap, pub items: Vec<i64> }`. "
            "Implement `pub fn win_new(cap: WinCap) -> Window`, "
            "`pub fn win_push(mut w: Window, val: i64)` (appending `val` and dropping the oldest element "
            "at index 0 whenever `items.len() == cap` so `items.len() <= cap` always holds), "
            "and `pub fn win_sum(w: Window) -> i64`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub type WinCap = u64 where self >= 1\n"
            "pub struct Window { pub cap: WinCap, pub items: Vec<i64> }\n"
            "pub fn win_new(cap: WinCap) -> Window\n"
            "pub fn win_push(mut w: Window, val: i64)\n"
            "pub fn win_sum(w: Window) -> i64"
        ),
        test_harness=(
            'test "bounded window keeps most recent cap elements" {\n'
            "    let w = win_new(3)\n"
            "    assert w.items.len() == 0 && win_sum(w) == 0\n"
            "    win_push(mut w, 10)\n"
            "    win_push(mut w, 20)\n"
            "    assert w.items.len() == 2 && win_sum(w) == 30\n"
            "    win_push(mut w, 30)\n"
            "    win_push(mut w, 40)\n"
            "    let want: Vec<i64> = [20, 30, 40]\n"
            "    assert w.items == want\n"
            "    assert win_sum(w) == 90\n"
            "    let w1 = win_new(1)\n"
            "    win_push(mut w1, 5)\n"
            "    win_push(mut w1, -3)\n"
            "    let want1: Vec<i64> = [-3]\n"
            "    assert w1.items == want1 && win_sum(w1) == -3\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub type WinCap = u64 where self >= 1\n\n"
            "pub struct Window { pub cap: WinCap, pub items: Vec<i64> }\n\n"
            "pub fn win_new(cap: WinCap) -> Window {\n"
            "    Window { cap, items: [] }\n"
            "}\n\n"
            "pub fn win_push(mut w: Window, val: i64) {\n"
            "    if w.items.len() >= w.cap {\n"
            "        let shifted: Vec<i64> = []\n"
            "        for i in 1..w.items.len() {\n"
            "            shifted.push(w.items[i])\n"
            "        }\n"
            "        w.items = shifted\n"
            "    }\n"
            "    w.items.push(val)\n"
            "}\n\n"
            "pub fn win_sum(w: Window) -> i64 {\n"
            "    let acc: i64 = 0\n"
            "    for v in w.items { acc += v }\n"
            "    acc\n"
            "}\n"
        ),
        negative_compile_cases=(
            'test "reject zero window cap" { let _ = win_new(0) }',
        ),
        required_signatures=(
            "pub type WinCap",
            "pub struct Window",
            "pub fn win_new(cap: WinCap) -> Window",
            "pub fn win_push(mut w: Window, val: i64)",
            "pub fn win_sum(w: Window) -> i64",
        ),
        tags=("confirm", "collection", "invariant", "where"),
    ),
    # 7. Typed effects + exhaustive error handling (multi-layer tested)
    Task(
        id="confirm-effects-kv-positive",
        split=Split.CONFIRM,
        family=TaskFamily.EFFECTS_AND_ERRORS,
        title="Typed KV Store effect with exhaustive lookup errors",
        provenance="blood-bench v0.1 confirmation split: effects and fails",
        prompt=(
            "In `namespace bench_task`, define `pub service Store { fn load(key: u64) -> Option<i64>; }`, "
            "`@derive(Copy, std.Eq) pub enum LoadErr { Missing, NonPositive }`, and "
            "`pub fn load_positive(key: u64) -> i64 needs { Store } fails { LoadErr }`. "
            "If `Store.load(key)` is `.None`, `fail .Missing`. If it is `.Some(v)` with `v <= 0`, "
            "`fail .NonPositive`. Otherwise return `v`."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "pub service Store { fn load(key: u64) -> Option<i64>; }\n"
            "@derive(Copy, std.Eq)\n"
            "pub enum LoadErr { Missing, NonPositive }\n"
            "pub fn load_positive(key: u64) -> i64 needs { Store } fails { LoadErr }"
        ),
        test_harness=(
            "priv layer Store.MockA: Store {\n"
            "    fn load(key: u64) -> Option<i64> {\n"
            "        if key == 1 { .Some(42) } else if key == 2 { .Some(0) } else { .None }\n"
            "    }\n"
            "}\n"
            "priv layer Store.MockB: Store {\n"
            "    fn load(key: u64) -> Option<i64> {\n"
            "        if key == 1 { .Some(-7) } else if key == 9 { .Some(123) } else { .None }\n"
            "    }\n"
            "}\n"
            'test "load_positive across two store layers" {\n'
            "    provide { Store.MockA } {\n"
            "        assert load_positive(1)? == 42\n"
            "        let e1 = load_positive(2) catch { LoadErr.Missing => 1, LoadErr.NonPositive => 2 }\n"
            "        assert e1 == 2\n"
            "        let e2 = load_positive(9) catch { LoadErr.Missing => 1, LoadErr.NonPositive => 2 }\n"
            "        assert e2 == 1\n"
            "    }\n"
            "    provide { Store.MockB } {\n"
            "        let e3 = load_positive(1) catch { LoadErr.Missing => 1, LoadErr.NonPositive => 2 }\n"
            "        assert e3 == 2\n"
            "        assert load_positive(9)? == 123\n"
            "    }\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "pub service Store { fn load(key: u64) -> Option<i64>; }\n\n"
            "@derive(Copy, std.Eq)\n"
            "pub enum LoadErr { Missing, NonPositive }\n\n"
            "pub fn load_positive(key: u64) -> i64 needs { Store } fails { LoadErr } {\n"
            "    let .Some(v) = Store.load(key) else {\n"
            "        fail LoadErr.Missing\n"
            "    }\n"
            "    if v <= 0 {\n"
            "        fail LoadErr.NonPositive\n"
            "    }\n"
            "    v\n"
            "}\n"
        ),
        required_signatures=(
            "pub service Store",
            "pub enum LoadErr",
            "pub fn load_positive(key: u64) -> i64 needs { Store } fails { LoadErr }",
        ),
        tags=("confirm", "effects", "fails"),
    ),
    # 8. Exhaustively checked finite-state machine
    Task(
        id="confirm-fsm-kiln",
        split=Split.CONFIRM,
        family=TaskFamily.MODEL_CHECK,
        title="Exhaustively checked ceramic kiln controller",
        provenance="blood-bench v0.1 confirmation split: exhaustive FSM verification",
        prompt=(
            "In `namespace bench_task`, define `@derive(Copy, std.Eq) pub enum Kiln { Cold, Warming, Firing }` "
            "and `@derive(Copy, std.Eq) pub enum KilnCmd { Heat, Quench }`. "
            "Implement `pub fn step_kiln(cur: Kiln, cmd: KilnCmd) -> Kiln` where `Heat` advances "
            "`Cold -> Warming -> Firing` (staying in `Firing`) and `Quench` returns `Cold` from any state, "
            "and `pub fn is_safe_kiln_step(from: Kiln, to: Kiln) -> bool` returning `false` only when "
            "`from == .Cold && to == .Firing` (never jump directly from Cold to Firing without Warming)."
        ),
        signature_hint=(
            "namespace bench_task\n"
            "@derive(Copy, std.Eq)\n"
            "pub enum Kiln { Cold, Warming, Firing }\n"
            "@derive(Copy, std.Eq)\n"
            "pub enum KilnCmd { Heat, Quench }\n"
            "pub fn step_kiln(cur: Kiln, cmd: KilnCmd) -> Kiln\n"
            "pub fn is_safe_kiln_step(from: Kiln, to: Kiln) -> bool"
        ),
        test_harness=(
            'test "exhaustive 3x2 kiln transition table and safety" {\n'
            "    assert step_kiln(.Cold, .Heat) == .Warming\n"
            "    assert step_kiln(.Warming, .Heat) == .Firing\n"
            "    assert step_kiln(.Firing, .Heat) == .Firing\n"
            "    assert step_kiln(.Cold, .Quench) == .Cold\n"
            "    assert step_kiln(.Warming, .Quench) == .Cold\n"
            "    assert step_kiln(.Firing, .Quench) == .Cold\n"
            "    assert !is_safe_kiln_step(.Cold, .Firing)\n"
            "    assert is_safe_kiln_step(.Cold, .Warming)\n"
            "    assert is_safe_kiln_step(.Cold, .Cold)\n"
            "    assert is_safe_kiln_step(.Warming, .Firing)\n"
            "    assert is_safe_kiln_step(.Warming, .Cold)\n"
            "    assert is_safe_kiln_step(.Firing, .Cold)\n"
            "    let states: Vec<Kiln> = [.Cold, .Warming, .Firing]\n"
            "    let cmds: Vec<KilnCmd> = [.Heat, .Quench]\n"
            "    for s in states {\n"
            "        for c in cmds {\n"
            "            assert is_safe_kiln_step(s, step_kiln(s, c))\n"
            "        }\n"
            "    }\n"
            "}\n"
        ),
        reference_solution=(
            "namespace bench_task\n\n"
            "@derive(Copy, std.Eq)\n"
            "pub enum Kiln { Cold, Warming, Firing }\n\n"
            "@derive(Copy, std.Eq)\n"
            "pub enum KilnCmd { Heat, Quench }\n\n"
            "pub fn step_kiln(cur: Kiln, cmd: KilnCmd) -> Kiln {\n"
            "    match cmd {\n"
            "        .Quench => .Cold,\n"
            "        .Heat => match cur {\n"
            "            .Cold => .Warming,\n"
            "            .Warming => .Firing,\n"
            "            .Firing => .Firing,\n"
            "        },\n"
            "    }\n"
            "}\n\n"
            "pub fn is_safe_kiln_step(from: Kiln, to: Kiln) -> bool {\n"
            "    !(from == .Cold && to == .Firing)\n"
            "}\n"
        ),
        required_signatures=(
            "pub enum Kiln",
            "pub enum KilnCmd",
            "pub fn step_kiln(cur: Kiln, cmd: KilnCmd) -> Kiln",
            "pub fn is_safe_kiln_step(from: Kiln, to: Kiln) -> bool",
        ),
        hidden_test_harness=(
            'test "independent safety predicate on nine state pairs" {\n'
            "    let states: Vec<Kiln> = [.Cold, .Warming, .Firing]\n"
            "    for src in states {\n"
            "        for dst in states {\n"
            "            assert is_safe_kiln_step(src, dst) == !(src == .Cold && dst == .Firing)\n"
            "        }\n"
            "    }\n"
            "}\n"
        ),
        tags=("confirm", "fsm", "exhaustive"),
    ),
)
