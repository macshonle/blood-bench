# Rebuilding the Blood distillation packs

Run from the repository root with Blood 0.0.28 build `43475fb3` on `PATH`.

```sh
uv run python scripts/build_distill_v3.py
uv run blood-bench check-overlap --pack runs/distill_v3_lang.jsonl --pack runs/distill_v3_mixed.jsonl
```

The [lock file](distill_v3.lock.json) identifies the local inputs and both outputs by SHA-256. A checkout needs three separately provisioned inputs. The repository contains the MIT recipe and hashes. The source material and generated training files stay outside Git.

| Option | Default input | Contents |
|---|---|---|
| `--vendor` | `vendor/blood` | Official `SKILL.md` and 16 `examples/**/*.blood` files for the pinned compiler |
| `--corpus` | `runs/blood_corpus_v2` | The original 140 `programs/**/*.blood` files and `mutations.tsv` |
| `--tokenizer` | `../dory2/model/tokenizer.json` | Local Dory 2.0 tokenizer |

The script reads the original source inputs directly. It needs no v1/v2 JSONL, recovery output, audit logs, model weights or network service. For WSL, pass `--blood-cmd "wsl blood"`. By default it checks the input hashes before compilation and the output hashes and counts before replacing either target file. `--refresh-lock` explicitly accepts a new corpus version and rewrites the lock. Review every changed input and both output distributions before accepting a new lock.

## How the recipe selects examples

1. Filter by parent and family before constructing any derivatives. Five vendor parents account for the 27 compiler-invalid v2 examples. Four algorithm parents account for 12 v2 examples in KMP, Fenwick, DSU and Kahn families. Four additional parents share stride, port, signed-clamp and bounded-window patterns with observed tasks. The catalog also excludes the port, bounded queue and run-length tasks. [Family assignments and source hashes](../blood_bench/families.py) record these decisions.
2. Generate 49 diagnostic repair pairs from the retained parents. Each mutation line has three pipe-delimited fields containing the program stem, a unique source span, and a replacement that must fail compilation. A literal `\n` represents a newline in the replacement. The compiler must reject the draft, refuse tests and pass the corrected program's tests.
3. Check teacher and student messages, tool data and targets for literal and identifier-normalized overlap against all four evaluation suites. Compile the serialized direct completions. For edits, reconstruct the file from its numbered read, parse the XML, dispatch the edit, verify the resulting source digest and run `blood check` in that exact workspace. A failed check stops publication.
4. Count Dory tokens with thinking disabled, the tiny anchor, the complete Build tools on action examples, and the assistant end marker. Drop whole examples above 2,048 student tokens. This excludes 51 source edits and 23 diagnostic edits from the 414 verified candidates. The full-skill teacher uses separate prefill. Nemotron lengths need their own tokenizer checks.

| Pack under `runs/` | Examples | Edit targets | Target tokens | Longest student sequence |
|---|---:|---:|---:|---:|
| `distill_v3_lang.jsonl` | 222 | 0 | 104,520 | 2,021 |
| `distill_v3_mixed.jsonl` | 340 | 118 | 119,494 | 2,045 |

The mixed arm adds 14,974 edit tokens to the same language examples. Both packs cover 173 families. Keep the mixed treatment separate in reporting. Equal epochs expose the model to different target-token counts, so control the training budget when comparing interventions. A clean overlap scan only addresses the tested matches and reviewed family assignments.
