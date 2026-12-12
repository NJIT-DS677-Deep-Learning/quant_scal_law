"""Primary analysis and verdict (PREREGISTRATION.md, sections 5 to 7).

Reads the per-configuration results files written by src/evaluate.py and prints the
verdict. Run from the repository root:

    python src/analysis.py --results experiments/results/wulver

The folder is required: each platform's results are kept in their own folder, and one
comparison uses one platform (README, "Clarifications after the freeze", entry 2).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

from matching import MODELS, checkpoints

BUDGET_ORDER = ["C0", "C0/4", "C0/16"]   # section 6


def result_path(results, model, step, precision):
    return Path(results) / f"{model}_step{step}_{precision}.json"


def load_result(results, model, step, precision):
    """The results file for one configuration, or None if it does not exist."""
    p = result_path(results, model, step, precision)
    return json.loads(p.read_text()) if p.exists() else None


def paired_interval(d, level=0.95):
    """Mean of d and its two-sided paired t interval with n - 1 degrees of freedom."""
    d = np.asarray(d, dtype=np.float64)
    n = len(d)
    mean = d.mean()
    half = stats.t.ppf(0.5 + level / 2, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return mean, mean - half, mean + half


def verdict_from_interval(lo, hi):
    if lo > 0:
        return "Claim holds"
    if hi < 0:
        return "Claim fails"
    return "Claim not supported"


def analyse_budget(results, budget):
    """Section 5 at one budget. Returns a dict describing A, B, d and the verdict.

    All results entering one comparison must come from a single platform
    (README, "Clarifications after the freeze", entry 2).
    """
    steps = checkpoints(budget)
    fp16, platforms = {}, set()
    for m in MODELS:
        r = load_result(results, m, steps[m], "fp16")
        if r is None:
            raise FileNotFoundError(f"missing 16-bit result: {result_path(results, m, steps[m], 'fp16')}")
        fp16[m] = r["mean_loss"]
        platforms.add(r["platform"])

    a = min(MODELS, key=lambda m: fp16[m])
    out = {"budget": budget, "fp16_mean_loss": fp16, "A": a}
    if a == MODELS[-1]:
        out["verdict"] = None   # no larger model: fall back to the next budget
        return out

    b = MODELS[MODELS.index(a) + 1]
    out["B"] = b
    ra = load_result(results, a, steps[a], "int4")
    rb = load_result(results, b, steps[b], "int4")
    if ra is None or rb is None:   # section 7
        out["verdict"] = "Untestable (A or B has no 4-bit result)"
        return out

    platforms |= {ra["platform"], rb["platform"]}
    assert len(platforms) == 1, f"results of budget {budget} come from more than one platform: {platforms}"
    out["platform"] = platforms.pop()
    assert ra["sample_sha256"] == rb["sample_sha256"], "A and B were evaluated on different samples"
    la, lb = np.asarray(ra["losses"]), np.asarray(rb["losses"])
    assert la.shape == lb.shape == (1000,), (la.shape, lb.shape)
    mean, lo, hi = paired_interval(la - lb)
    out.update({"int4_mean_loss": {a: float(la.mean()), b: float(lb.mean())},
                "n": len(la), "mean_d": float(mean), "ci95": [float(lo), float(hi)],
                "verdict": verdict_from_interval(lo, hi)})
    return out


def primary_verdict(results):
    """Apply section 5 with the fallback order of section 6. Returns the list of budget analyses."""
    analyses = []
    for budget in BUDGET_ORDER:
        res = analyse_budget(results, budget)
        analyses.append(res)
        if res["verdict"] is not None:
            return analyses
    analyses.append({"verdict": "Untestable with these models"})
    return analyses


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", required=True, help="folder of results files, e.g. experiments/results/wulver")
    args = parser.parse_args()
    for res in primary_verdict(args.results):
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
