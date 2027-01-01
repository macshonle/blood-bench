# confirm_v2 proposal

**Draft for review.** No tasks, prompts, reference implementations, test inputs or seeds have been frozen. No model has seen or run this suite. Keep the eight previously observed tasks as development regressions under their existing IDs.

## Scope and sampling

Propose **14 independent families**, one single-package Blood task per family. Reserve these slots without publishing the particular problems. Each task must be solvable using the approved language guide, without external dependencies or I/O.

| Slots | Skill sampled | Conditions for acceptance |
|---:|---|---|
| 4 | Author and propagate refinements | Four different proof obligations. Each requires both a positive consumer and compiler rejection of invalid inputs |
| 3 | Ownership and collections | Three different transformations. Specify invariants under empty and nontrivial input, ordering and aliasing |
| 3 | Typed effects and recoverable errors | Distinct effect protocols. Test invocation order, successful results and the exact error path |
| 2 | State machines | Different transition structures. Enumerate the finite state space and test both legality and outcomes |
| 2 | Unfamiliar algorithms from supplied pseudocode | Different algorithm families. Use an independent small-input oracle and adversarial boundary cases |

## Admission and blinding

1. After approval, a curator outside model selection drafts surplus candidates privately. Assign parent and semantic family IDs before scoring. Reject variants that share a solution strategy, proof template or scaffold with another candidate, any observed suite or training example. Renaming, changing units and wrapping an existing algorithm all count as reuse.
2. Require **zero shared families** with both locked [v3 packs](../scripts/distill_v3.lock.json), including all 173 current families, quarantined parents, derivatives, guide and snapshot material. Also compare against other training slices, eval, confirm8, Plan and Control. Run bidirectional literal and identifier-normalized scans over prompts, code, tests and tool context. Two reviewers must independently clear the nearest matches. Replace disputed candidates before sealing. A matching group ID alone cannot rule out semantic reuse.
3. Under Blood 0.0.28 build `43475fb3`, require passing references and public calls from a separate namespace. Require intentional starter failures, a failed no-op and at least two plausible wrong implementations killed by hidden checks per task. Verify static rejection reasons independently of behavior. Only visible tests and their diagnostics may reach the model.
4. Seal a private manifest with hashes of the task files, hidden tests, oracle, compiler, harness and contamination review. Publish only its digest before opening. Keep answers, metadata that reveals solutions and held-back tests outside all model-accessible filesystems. Use an isolated runner without network access. Do not add a public CLI preset at this stage.

## Proposed decision rule

Select one candidate and a matched frozen baseline from development results before unsealing. Record checkpoint, adapter, tokenizer, guide and pack hashes, selection rule, training seeds and budgets. The proposed primary comparison is paired first-attempt direct success with the tiny anchor, greedy decoding and an identical 2,048-token cap. Report success after at most two visible-feedback repairs separately. Never use hidden outcomes to trigger retries.

Report the 14 paired outcomes, wins, losses, ties, the absolute difference in success rates and a two-sided exact paired sign test on discordant families. Report uncertainty and token costs. Repeated seeds are nested within families. This small study can leave substantial uncertainty. Record infrastructure failures explicitly and resolve them under a blinded, prespecified rerun rule. Retire the set to development after the single confirmatory comparison. Any later model selection needs another sealed set.
