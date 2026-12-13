# Superseded results

`verdict_eval-v1.json` is the first output of `src/analysis.py --results experiments/results/wulver`,
run once on December 12, 2026 on the 45 results produced at tag `eval-v1` (commit `b82835f`).
It is kept as a record and is superseded: all nine `pythia-2.8b` results at `eval-v1` were computed
on the final model's weights instead of the requested intermediate checkpoints (see README,
"Clarifications after the freeze", entry 5), and the verdict it reports ("Untestable with these
models") rests on them.
