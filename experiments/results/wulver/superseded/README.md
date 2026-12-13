# Superseded results

`verdict_eval-v1.json` is the first output of `src/analysis.py --results experiments/results/wulver`,
run once on December 12, 2026 on the 45 results produced at tag `eval-v1` (commit `b82835f`).
It is kept as a record and is superseded: all nine `pythia-2.8b` results at `eval-v1` were computed
on the final model's weights instead of the requested intermediate checkpoints (see README,
"Clarifications after the freeze", entry 5), and the verdict it reports ("Untestable with these
models") rests on them.

The 45 results files `pythia-*_step*_*.json` in this folder are the full set produced at tag
`eval-v1` (git_commit `b82835f`). They were moved here unchanged before the re-run at tag
`eval-v2` (commit `e4fcbec`). The nine `pythia-2.8b` files are invalid for the reason above.
The other 36 load the same weight files at `eval-v2` (see `experiments/checkpoint_audit.json`)
and are kept for the reproduction check of the re-run.
