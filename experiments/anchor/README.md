# Replication anchor and checkpoint verification

All files here come from LAMBADA (`lambada_openai`, zero-shot, float16) run with the LM Evaluation
Harness 0.4.13 on Colab through `src/anchor.py`. No BBC data is used.

| Files | What they are |
|---|---|
| `published.json` | values published in `EleutherAI/pythia` (commit `a19eecb`), with file paths and the README warning |
| `pythia-<size>.json` (5 files) | final checkpoints (step 143000), the replication anchor of the report |
| `comparison.csv` | the five final checkpoints against the published values |
| `pythia-<size>_step<N>.json` (27 files) | intermediate checkpoints: the evaluated ones, their published neighbour steps and the steps 1,000 away from the four failed bracketing checks |
| `checkpoint_verification.csv` | one row per evaluated checkpoint: exact match or bracketing result (README, "Clarifications after the freeze", entry 6) |

## Commit recorded in the verification files

The 26 verification results files that record `git_commit` `1613606` were run while `src/anchor.py`
had uncommitted changes. The changes were for reporting only: reading published values,
bracketing, neighbour and local-variation columns, and the verification table. The loading of
the weights and the harness call were the same as in the committed file. Three versions of the
file were used, identified by their SHA-256:

| Runs | `src/anchor.py` SHA-256 |
|---|---|
| six exact-match runs (pythia-410m 512; pythia-1b 3000, 1000, 256; pythia-2.8b 256, 64) | `8f408396…` |
| seven bracketing runs (pythia-70m 36000, 9000; pythia-160m 32000, 8000, 2000; pythia-410m 9000, 2000) | `a8851a5f18c9a7c8c0fe994dead723444a45055817604b0d162478b633edee1f` |
| 13 neighbour and local-variation runs | `0a0f6d190a381c4aa88508ffe7f32cae8118a8b020030af4902bec1cc3046a94` (committed as `7d785e4`) |

The `weights` record in each results file (repository, branch commit, layout, file names and
SHA-256 hashes from the Hub metadata) identifies exactly what was loaded, independently of the
code commit. `pythia-2.8b_step1000.json` was run from the committed code (`69b4d4b`), and the five
final-checkpoint files from `664fd9f`.
