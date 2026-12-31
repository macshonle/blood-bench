"""Regression tests for grader soundness, interface checks, shadow grading, and split isolation.

Every compiler-level anti-cheat test constructs its bad submission by making ONE
targeted mutation to the task's passing `reference_solution`, then asserts BOTH
that the submission fails AND that it fails at the exact intended stage (e.g.
`check_ok=True, test_ok=False` for behavioral bugs, `interface_ok=False` for
weakened signatures, `negative_rejects_ok=False` for missing static refinement
rejections, and `failure_stage="policy"` for forbidden patterns).
"""

from __future__ import annotations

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
    _strip_line_comments,
    evaluate_task,
    grade_shadow_pair,
    grade_solution,
)
from blood_bench.schema import ContextMode, GradeResult, Split


def get_task(task_id: str):
    for task in get_tasks():
        if task.id == task_id:
            return task
    raise KeyError(task_id)


class GraderSoundnessUnitTests(unittest.TestCase):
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
            ("    std.num.min(x, 31)", "compiler_rejected_valid"),
            ("    Slot(x)", "runtime_trap_both"),
        ]
        for body, expected in cases:
            res = grade_shadow_pair(task, body)
            self.assertEqual(res.regime, expected, f"body={body!r} got {res}")


if __name__ == "__main__":
    unittest.main()
