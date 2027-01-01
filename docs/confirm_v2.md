# confirm_v2 proposal

**Draft for review.** No tasks, prompts, reference implementations, test inputs or seeds have been frozen. No model has seen or run this suite. Keep the eight previously observed tasks as development regressions under their existing IDs.

## Scope and sampling

Propose **20 independent families**, one single-package Blood task per family. Reserve these slots without publishing the particular problems. Each task must be solvable using the approved language guide, without external dependencies or I/O.

| Slots | Skill sampled | Conditions for acceptance |
|---:|---|---|
| 6 | Author and propagate refinements | Six different proof obligations. Each requires both a positive consumer and compiler rejection of invalid inputs |
| 4 | Ownership and collections | Four different transformations. Specify invariants under empty and nontrivial input, ordering and aliasing |
| 4 | Typed effects and recoverable errors | Distinct effect protocols. Test invocation order, successful results and the exact error path |
| 3 | State machines | Different transition structures. Enumerate the finite state space and test both legality and outcomes |
| 3 | Unfamiliar algorithms from supplied pseudocode | Different algorithm families. Use an independent small-input oracle and adversarial boundary cases |

## Admission and blinding

1. After approval, a curator outside model selection drafts surplus candidates privately. Assign parent and semantic family IDs before scoring. Reject variants that share a solution strategy, proof template or scaffold with another candidate, any observed suite or training example. Renaming, changing units and wrapping an existing algorithm all count as reuse.
2. Require **zero shared families** with both locked [v3 packs](../scripts/distill_v3.lock.json), including all 173 current families, quarantined parents, derivatives, guide and snapshot material. Also compare against other training slices, eval, confirm8, Plan and Control. Run bidirectional literal and identifier-normalized scans over prompts, code, tests and tool context. Two reviewers must independently clear the nearest matches. Replace disputed candidates before sealing. A matching group ID alone cannot rule out semantic reuse.
3. Under Blood 0.0.28 build `43475fb3`, require passing references and public calls from a separate namespace. Require intentional starter failures, a failed no-op and at least two plausible wrong implementations killed by hidden checks per task. Verify static rejection reasons independently of behavior. Only visible tests and their diagnostics may reach the model.
4. Seal a private manifest with hashes of the task files, hidden tests, oracle, compiler, harness and contamination review. Publish only its digest before opening. Keep answers, metadata that reveals solutions and held-back tests outside all model-accessible filesystems. Use an isolated runner without network access. Do not add a public CLI preset at this stage.

## Proposed decision rule

Select one candidate and a matched frozen baseline from development results before unsealing. Record checkpoint, adapter, tokenizer, guide and pack hashes, selection rule, training seeds and budgets. The proposed primary comparison is paired first-attempt direct success with the tiny anchor, greedy decoding and an identical 2,048-token cap. Report success after at most two visible-feedback repairs separately. Never use hidden outcomes to trigger retries.

Report the 20 paired outcomes, wins, losses, ties, the absolute difference in success rates and a two-sided exact paired sign test on discordant families. Report uncertainty and token costs. Repeated seeds are nested within families. This small study can leave substantial uncertainty. Record infrastructure failures explicitly and resolve them under a blinded, prespecified rerun rule. Retire the set to development after the single confirmatory comparison. Any later model selection needs another sealed set.

## Detectable effects at N = 20

Use a two-sided exact sign test at **α = 0.05** for the single locked comparison. With 20 discordant families, 15 wins and five losses suffice (p = 0.0414, observed gain 50 percentage points). The smallest significant positive difference with ties is six wins and no losses (p = 0.03125, gain 30 points). With fewer than six discordant families, no outcome is significant.

Prospective power depends on how often outcomes differ. Assume independent, identically distributed pairs for planning. Write `q = P(win) + P(loss)` and `Δ = P(win) − P(loss)`, the absolute change in success probability. Draw the number of disagreements `M ~ Binomial(20, q)` and conditional wins `W | M ~ Binomial(M, (1 + Δ/q)/2)`. For each possible pair `(m,w)`, reject if `2 × sum(comb(m,k) for k = 0…min(w,m−w)) / 2^m ≤ 0.05`. Sum the joint probabilities of all rejecting pairs. The minimum detectable effect (MDE) is the smallest positive Δ giving 80% power, found by bisection on [0, q].

| Discordance q | Power at +10 points | Power at +20 points | MDE at 80% power |
|---:|---:|---:|---:|
| 25% | 4.0% | 20.1% | Unattainable (maximum power 38.3%) |
| 50% | 5.0% | 15.1% | +43.1 points |
| 75% | 4.9% | 12.0% | +53.9 points |
| 100% | 6.2% | 12.7% | +59.7 points |

These are sensitivity scenarios. The realized tie rate and heterogeneity across skill strata are unknown. At this size a nonsignificant result leaves even large gains plausible. Do not infer equivalence or add seeds as independent families.
