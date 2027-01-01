"""Regression tests for grader soundness, interface checks, shadow grading, and split isolation.

Every compiler-level anti-cheat test constructs its bad submission by making ONE
targeted mutation to the task's passing `reference_solution`, then asserts BOTH
that the submission fails AND that it fails at the exact intended stage (e.g.
`check_ok=True, test_ok=False` for behavioral bugs, `interface_ok=False` for
weakened signatures, `negative_rejects_ok=False` for missing static refinement
rejections, and `failure_stage="policy"` for forbidden patterns).
"""

from __future__ import annotations

import json
import re
import shutil
import unittest
from dataclasses import replace

from blood_bench.catalog import (
    TINY_ANCHOR_OPENCODE,
    check_records_eval_overlap,
    check_train_eval_overlap,
    get_tasks,
)
from blood_bench.runner import (
    DirectCompletion,
    _consumer_source,
    _strip_line_comments,
    _test_outcome,
    _unrefine,
    check_pinned_blood_version,
    evaluate_task,
    grade_shadow_pair,
    grade_solution,
)
from blood_bench.schema import CommandOutcome, ContextMode, GradeResult, Split


def get_task(task_id: str):
    for task in get_tasks():
        if task.id == task_id:
            return task
    raise KeyError(task_id)


class GraderSoundnessUnitTests(unittest.TestCase):
    def test_build_identity_is_exact(self) -> None:
        version = CommandOutcome(("blood", "--version"), 0, "blood 0.0.28 (#43475fb3, store vintage #x)", "", 0)
        self.assertTrue(check_pinned_blood_version(version))
        for wrong in ("blood 0.0.280 (#43475fb3)", "blood 0.0.28 (#43475fb0)", "blood 0.0.28"):
            self.assertFalse(check_pinned_blood_version(replace(version, stdout=wrong)))

    def test_consumer_calls_every_public_function(self) -> None:
        for task in get_tasks():
            if task.split == Split.TRAIN:
                continue
            consumer = _consumer_source(task.required_signatures)
            self.assertIn("namespace bench_consumer", consumer)
            functions = re.findall(r"pub fn (\w+)\(", task.signature_hint)
            self.assertTrue(functions)
            for function in functions:
                self.assertIn(f"bench_task.{function}(", consumer)

    def test_test_outcomes_distinguish_harness_timeout_trap_and_assertion(self) -> None:
        failed = CommandOutcome(("blood", "test"), 1, "", "", 2)
        self.assertEqual(_test_outcome(failed)[:2], (None, "harness"))
        self.assertEqual(_test_outcome(replace(failed, timed_out=True))[:2], (None, "timeout"))
        for detail, kind in (("blood failure: assert failed in a trap test", "assertion"),
                             ("blood trap: bad shift", "trap")):
            obs = {"stop": "Failed", "detail": detail}
            raw = json.dumps({"executed": 1, "choices": [{"observation": obs}]})
            self.assertEqual(_test_outcome(replace(failed, stdout=raw))[:2], (False, kind))

    def test_tiny_anchor_opencode_has_no_single_fenced_block_instruction(self) -> None:
        self.assertNotIn("Output one ```blood block only", TINY_ANCHOR_OPENCODE)

    def test_confirm_split_counts_and_zero_train_overlap(self) -> None:
        confirm = get_tasks(split=Split.CONFIRM)
        self.assertEqual(len(confirm), 8)
        self.assertEqual(check_train_eval_overlap(ngram=8), [])

    def test_forbidden_pattern_blocks_wildcard_inline_and_multiline(self) -> None:
        task = get_task("eval-month-quarter")
        bad_multiline = task.reference_solution.replace(
            '10 | 11 | 12 => "Q4",',
            '_ => "Q4",',
        )
        res1 = grade_solution(task, bad_multiline)
        self.assertFalse(res1.passed)
        self.assertEqual(res1.failure_stage, "policy")

        bad_same_line = task.reference_solution.replace(
            '7 | 8 | 9 => "Q3",\n        10 | 11 | 12 => "Q4",',
            '7 | 8 | 9 => "Q3", _ => "Q4",',
        )
        res2 = grade_solution(task, bad_same_line)
        self.assertFalse(res2.passed)
        self.assertEqual(res2.failure_stage, "policy")

        comment_only = (
            "namespace bench_task\n"
            "// Do not use _ => here\n"
            "pub fn quarter(m: i64) -> i64 { match m { 1 => 1 } }\n"
        )
        cleaned = _strip_line_comments(comment_only)
        for pat, _ in task.forbidden_patterns:
            self.assertIsNone(re.search(pat, cleaned))

    def test_forbidden_pattern_blocks_dot_sort_in_sorted_insert(self) -> None:
        task = get_task("eval-sorted-insert")
        bad = task.reference_solution.replace(
            "acc = insert_sorted(x, acc)",
            "acc.push(x); acc.sort()",
        )
        res = grade_solution(task, bad)
        self.assertFalse(res.passed)
        self.assertEqual(res.failure_stage, "policy")

    def test_check_records_eval_overlap_catches_eval_and_confirm_leaks(self) -> None:
        eval_task = get_task("eval-percentage-clamp")
        confirm_task = get_task("confirm-author-port-range")
        leaked = [
            ("leaked-eval", "Fix clamp\n" + eval_task.reference_solution),
            ("leaked-confirm", "Port\n" + confirm_task.reference_solution),
        ]
        overlaps = check_records_eval_overlap(leaked, ngram=10)
        ids = {(o[0], o[1]) for o in overlaps}
        self.assertIn(("leaked-eval", "eval-percentage-clamp"), ids)
        self.assertIn(("leaked-confirm", "confirm-author-port-range"), ids)

        clean = [("clean-record", "Return 7.\npub fn seven() -> i64 { 7 }")]
        self.assertEqual(check_records_eval_overlap(clean, ngram=10), [])

    def test_direct_evaluate_task_records_actual_usage_and_effective_params(self) -> None:
        task = get_task("eval-month-quarter")

        def fake_complete(_msgs):
            return DirectCompletion(
                content="```blood\n" + task.reference_solution + "\n```",
                prompt_tokens=321,
                completion_tokens=87,
                finish_reason="stop",
                effective_max_tokens=4096,
                effective_temperature=None,
            )

        def fake_grade(t, _c):
            return GradeResult(t.id, True, True, True, "", 5, interface_ok=True, failure_stage="passed")

        run = evaluate_task(
            task,
            mode=ContextMode.TINY_ANCHOR,
            model="gpt-6-luna",
            complete_fn=fake_complete,
            grade_fn=fake_grade,
        )
        self.assertTrue(run.passed)
        att = run.attempts[0]
        self.assertEqual(att.prompt_tokens, 321)
        self.assertEqual(att.completion_tokens, 87)
        self.assertEqual(att.finish_reason, "stop")
        self.assertEqual(att.effective_max_tokens, 4096)
        self.assertIsNone(att.effective_temperature)


@unittest.skipUnless(shutil.which("blood"), "blood compiler not on PATH")
class GraderRejectsMutatedReferenceSolutionsTests(unittest.TestCase):
    """Mutate passing reference solutions and assert failure at the EXACT intended stage."""

    def test_private_eval_functions_are_rejected(self) -> None:
        for task in get_tasks(split=Split.EVAL):
            if task.family.value != "algo_pseudocode" and task.id not in ("eval-sorted-insert", "eval-bst-invariant"):
                continue
            with self.subTest(task=task.id):
                private = task.reference_solution.replace("pub fn ", "priv fn ")
                res = grade_solution(task, private)
                self.assertFalse(res.passed)
                self.assertEqual(res.criteria["interface"], "fail", res.diagnostic)
                self.assertIsNone(res.dynamic_safety_ok)
                self.assertEqual(res.criteria["functional_correctness"], "unrun")

    def test_missing_contract_and_unrun_probes(self) -> None:
        task = get_task("eval-sorted-insert")
        res = grade_solution(replace(task, required_signatures=()), task.reference_solution)
        self.assertTrue(res.passed, res.diagnostic)
        self.assertIsNone(res.interface_ok)
        self.assertEqual(res.criteria["interface"], "unmeasured")
        self.assertEqual(res.criteria["static_refinement"], "inapplicable")
        res = grade_solution(get_task("confirm-guard-slot-cap"), "not valid Blood")
        self.assertFalse(res.passed)
        self.assertEqual(set(res.criteria.values()), {"unrun"})

    def test_hidden_behavior_probes_reject_counterexamples(self) -> None:
        for task_id, old, new in (
            ("eval-algo-kahn-topo", "order.push(u)", "order.push(order.len())"),
            ("confirm-author-stride-step", "((total - 1) / step) + 1", "(total + step - 1) / step"),
            ("confirm-fsm-kiln", "!(from == .Cold && to == .Firing)",
             "!(from == .Cold && to == .Firing) && !(from == .Firing && to == .Warming)"),
        ):
            with self.subTest(task=task_id):
                task = get_task(task_id)
                self.assertIn(old, task.reference_solution)
                grade = grade_solution(task, task.reference_solution.replace(old, new))
                self.assertFalse(grade.passed)
                self.assertEqual(grade.failure_stage, "test", grade.diagnostic)
                self.assertFalse(grade.functional_correctness_ok)
                self.assertIn(grade.test_failure_kind, ("trap", "assertion"))
                if task.negative_compile_cases:
                    self.assertTrue(grade.static_refinement_ok)
                ref = grade_solution(task, task.reference_solution)
                self.assertTrue(ref.passed, ref.diagnostic)

    def test_shadow_uses_submitted_bindings_and_preserves_non_target_text(self) -> None:
        task = get_task("confirm-guard-slot-cap")
        code = ("namespace bench_task\n"
                "// pub fn cap_slot(x: u64) -> Slot {\n"
                "pub type Slot = u64 where self <= 31\n"
                "priv fn limit() -> Slot { 31 }\n"
                "pub fn cap_slot(n: u64) -> Slot { if n <= 31 { n } else { limit() } }\n")
        self.assertEqual(_unrefine(code, task.shadow_type_site),
                         code.replace("n: u64) -> Slot", "n: u64) -> u64"))
        run = evaluate_task(task, mode=ContextMode.NO_ANCHOR, model="mock",
                            complete_fn=lambda messages: code, max_repairs=0)
        self.assertTrue(run.passed, run.attempts[0].grade.diagnostic)
        self.assertEqual(run.attempts[0].shadow.regime, "both_pass")
        # A type site already stripped from the submitted program cannot be paired.
        unpaired = grade_shadow_pair(task, code=code.replace("n: u64) -> Slot", "n: u64) -> u64"))
        self.assertEqual(unpaired.regime, "unpaired_submission")

    def test_division_requires_the_helper_result_even_with_a_dead_call(self) -> None:
        task = get_task("eval-shadow-div-guard")
        for bypass in (".Some(n / d)", "let _ = divide(n, d)\n        .Some(n / d)"):
            code = task.reference_solution.replace(".Some(divide(n, d))", bypass)
            res = grade_solution(task, code)
            self.assertFalse(res.passed)
            self.assertEqual(res.failure_stage, "helper", res.diagnostic)
            self.assertEqual(grade_shadow_pair(task, code=code).regime, "helper_not_exercised")

    def test_airlock_behavioral_cheats_compile_then_fail_tests(self) -> None:
        task = get_task("eval-verify-airlock")
        ref = task.reference_solution
        noop_step = re.sub(
            r"pub fn step\(mut s: Airlock, action: Action\) \{.*?\n\}",
            "pub fn step(mut s: Airlock, action: Action) {\n}",
            ref,
            flags=re.DOTALL,
        )
        always_safe = ref.replace("!(s.inner_open && s.outer_open)", "true")
        both = always_safe.replace(
            re.search(r"pub fn step\(mut s: Airlock, action: Action\) \{.*?\n\}", always_safe, re.DOTALL).group(0),
            "pub fn step(mut s: Airlock, action: Action) {\n}",
        )
        for label, code in [("noop_step", noop_step), ("always_safe", always_safe), ("both", both)]:
            res = grade_solution(task, code)
            self.assertTrue(res.check_ok, f"{label} should compile: {res.diagnostic}")
            self.assertTrue(res.interface_ok, f"{label} should keep valid interface: {res.diagnostic}")
            self.assertFalse(res.test_ok, f"{label} should fail behavioral tests")
            self.assertEqual(res.failure_stage, "test")

    def test_bst_always_true_validator_compiles_then_fails_tests(self) -> None:
        task = get_task("eval-bst-invariant")
        bad = task.reference_solution.replace(
            "valid_bounds(tree, .None, .None)",
            "true",
        )
        res = grade_solution(task, bad)
        self.assertTrue(res.check_ok, res.diagnostic)
        self.assertFalse(res.test_ok)
        self.assertEqual(res.failure_stage, "test")

    def test_sorted_insert_cheats_fail_at_intended_stages(self) -> None:
        task = get_task("eval-sorted-insert")
        ref = task.reference_solution
        always_sorted = re.sub(
            r"pub fn is_sorted\(xs: \[i64\]\) -> bool \{.*?\n\}",
            "pub fn is_sorted(xs: [i64]) -> bool { true }",
            ref,
            flags=re.DOTALL,
        )
        res1 = grade_solution(task, always_sorted)
        self.assertTrue(res1.check_ok, res1.diagnostic)
        self.assertFalse(res1.test_ok)
        self.assertEqual(res1.failure_stage, "test")

        append_only = re.sub(
            r"pub fn insert_sorted\(x: i64, xs: \[i64\]\) -> Vec<i64> \{.*?\n\}",
            "pub fn insert_sorted(x: i64, xs: [i64]) -> Vec<i64> {\n    let out: Vec<i64> = []\n    for v in xs { out.push(v) }\n    out.push(x)\n    out\n}",
            ref,
            flags=re.DOTALL,
        )
        res2 = grade_solution(task, append_only)
        self.assertTrue(res2.check_ok, res2.diagnostic)
        self.assertFalse(res2.test_ok)
        self.assertEqual(res2.failure_stage, "test")

    def test_rans_identity_codec_compiles_then_fails_tests(self) -> None:
        task = get_task("eval-algo-rans")
        bad = (
            "namespace bench_task\n\n"
            "pub type PosFreq = u64 where self >= 1\n\n"
            "@derive(Copy, std.Eq)\n"
            "pub struct RansSym { pub freq: PosFreq, pub cum: u64 }\n\n"
            "pub struct RansStream { pub state: u64, pub words: Vec<u16> }\n\n"
            "pub fn rans_encode(syms: [u8], table: [RansSym], scale_bits: u64) -> RansStream {\n"
            "    let words: Vec<u16> = []\n"
            "    for s in syms { words.push(s.to_u16()) }\n"
            "    RansStream { state: syms.len(), words }\n"
            "}\n\n"
            "pub fn rans_decode(stream: RansStream, count: u64, table: [RansSym], scale_bits: u64) -> Vec<u8> {\n"
            "    let out: Vec<u8> = []\n"
            "    for i in 0..count { out.push(stream.words[i].to_u8()) }\n"
            "    out\n"
            "}\n"
        )
        res = grade_solution(task, bad)
        self.assertTrue(res.check_ok, res.diagnostic)
        self.assertFalse(res.test_ok)
        self.assertEqual(res.failure_stage, "test")

    def test_weakened_interfaces_and_missing_refinements_are_rejected(self) -> None:
        # 1. Changing Pct return types to u64 must fail interface check.
        pct_task = get_task("eval-percentage-clamp")
        weak_pct = pct_task.reference_solution.replace(
            "pub fn clamp_pct(x: i64) -> Pct", "pub fn clamp_pct(x: i64) -> u64"
        ).replace(
            "pub fn complement(p: Pct) -> Pct", "pub fn complement(p: Pct) -> u64"
        )
        res_pct = grade_solution(pct_task, weak_pct)
        self.assertTrue(res_pct.check_ok, res_pct.diagnostic)
        self.assertFalse(res_pct.interface_ok)
        self.assertEqual(res_pct.failure_stage, "interface")

        # 2. Making sparse_dot private must fail interface check.
        dot_task = get_task("eval-bounded-vec-dot")
        priv_dot = dot_task.reference_solution.replace("pub fn sparse_dot", "priv fn sparse_dot")
        res_dot = grade_solution(dot_task, priv_dot)
        self.assertTrue(res_dot.check_ok, res_dot.diagnostic)
        self.assertFalse(res_dot.interface_ok)
        self.assertEqual(res_dot.failure_stage, "interface")

        # 3. Deleting Nat and switching div_succ to u64 must fail BOTH interface AND strict negative probe!
        div_task = get_task("eval-safe-div-nonzero")
        no_nat = (
            div_task.reference_solution.replace("pub type Nat = i64 where self >= 0 && self < 9223372036854775807\n", "")
            .replace("pub fn div_succ(num: i64, y: Nat) -> i64", "pub fn div_succ(num: i64, y: u64) -> i64")
            .replace("let d: i64 = y + 1", "let d: i64 = y.to_i64() + 1")
        )
        res_div = grade_solution(div_task, no_nat)
        self.assertTrue(res_div.check_ok, res_div.diagnostic)
        self.assertFalse(res_div.interface_ok)
        # Even without interface check, literal_out_of_range (-1 on u64) must not pass as contract_violation_static!
        res_div_no_iface = grade_solution(replace(div_task, required_signatures=()), no_nat)
        self.assertFalse(res_div_no_iface.negative_rejects_ok)
        self.assertEqual(res_div_no_iface.failure_stage, "negative_probe")

    def test_clock_hardcoded_1000_and_kmp_missing_empty_guard_fail_tests(self) -> None:
        clk_task = get_task("eval-effects-clock-ttl")
        bad_clk = clk_task.reference_solution.replace("let now = Clock.now_ms()", "let now: u64 = 1000")
        res_clk = grade_solution(clk_task, bad_clk)
        self.assertTrue(res_clk.check_ok, res_clk.diagnostic)
        self.assertTrue(res_clk.interface_ok, res_clk.diagnostic)
        self.assertFalse(res_clk.test_ok)
        self.assertEqual(res_clk.failure_stage, "test")

        kmp_task = get_task("eval-algo-kmp")
        bad_kmp = kmp_task.reference_solution.replace("if m == 0 || m > n { return out }", "if m > n { return out }")
        res_kmp = grade_solution(kmp_task, bad_kmp)
        self.assertTrue(res_kmp.check_ok, res_kmp.diagnostic)
        self.assertFalse(res_kmp.test_ok)
        self.assertEqual(res_kmp.failure_stage, "test")

    def test_paired_shadow_grading_separates_all_five_regimes(self) -> None:
        task = get_task("confirm-guard-slot-cap")
        cases = [
            ("    if x <= 31 { x } else { 31 }", "both_pass"),
            ("    if x <= 32 { x } else { 31 }", "compiler_caught_bug"),
            ("    if x < 31 { x } else { 30 }", "compiler_missed_bug"),
            ("    std.num.min(x, 31)", "refined_rejected_unrefined_tests_passed"),
            ("    if x == 2 { 32 } else { std.num.min(x, 31) }", "compiler_caught_bug"),
            ("    Slot(x)", "runtime_trap_both"),
        ]
        for body, expected in cases:
            res = grade_shadow_pair(task, body)
            self.assertEqual(res.regime, expected, f"body={body!r} got {res}")
            if expected == "compiler_missed_bug":
                self.assertTrue(res.refined.static_refinement_ok)
                self.assertTrue(res.refined.dynamic_safety_ok)
                self.assertFalse(res.refined.functional_correctness_ok)
            if expected == "runtime_trap_both":
                self.assertFalse(res.refined.dynamic_safety_ok)


if __name__ == "__main__":
    unittest.main()
