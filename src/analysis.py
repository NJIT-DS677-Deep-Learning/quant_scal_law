"""Primary analysis and verdict (PREREGISTRATION.md, sections 5 to 7).

Reads the per-configuration results files written by src/evaluate.py, prints the
verdict and saves it as verdict.json in the results folder. Run from the repository root:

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


class ResultsError(ValueError):
    """A results file is unusable or inconsistent with the others of its comparison."""


def check_files(files):
    """Refuse non-finite or inconsistent results files ({label: result dict}).

    Each file must hold 1,000 finite losses with a finite mean, batch size 1 and smoke
    false and must record the weight files it loaded; all must share sample_sha256, platform,
    GPU name and git commit (README, "Clarifications after the freeze", entries 2 to 5).
    """
    for label, r in files.items():
        losses = np.asarray(r["losses"], dtype=np.float64)
        if not np.isfinite(losses).all() or not np.isfinite(r["mean_loss"]):
            raise ResultsError(f"{label}: non-finite loss values")
        if r["n_docs"] != 1000 or losses.shape != (1000,):
            raise ResultsError(f"{label}: expected 1000 documents, found n_docs={r['n_docs']}, {losses.size} losses")
        if r["batch_size"] != 1:
            raise ResultsError(f"{label}: batch_size is {r['batch_size']}, expected 1")
        if r["smoke"] is not False:
            raise ResultsError(f"{label}: smoke run, not an evaluation run")
        if not r.get("weights", {}).get("files"):
            raise ResultsError(f"{label}: no record of the weight files loaded")
    for key in ["sample_sha256", "platform", "gpu", "git_commit"]:
        values = {r[key] for r in files.values()}
        if len(values) != 1:
            raise ResultsError(f"results of one comparison differ in {key}: "
                               + ", ".join(f"{label}={r[key]}" for label, r in files.items()))


def analyse_budget(results, budget):
    """Section 5 at one budget. Returns a dict describing A, B, d and the verdict.

    The five 16-bit files are checked before A is chosen, and all seven files (five 16-bit,
    A and B at 4-bit) together before d is computed.
    """
    steps = checkpoints(budget)
    files = {}
    for m in MODELS:
        r = load_result(results, m, steps[m], "fp16")
        if r is None:
            raise FileNotFoundError(f"missing 16-bit result: {result_path(results, m, steps[m], 'fp16')}")
        files[f"{m} fp16"] = r
    check_files(files)
    fp16 = {m: files[f"{m} fp16"]["mean_loss"] for m in MODELS}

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

    files.update({f"{a} int4": ra, f"{b} int4": rb})
    check_files(files)
    out.update({"platform": ra["platform"], "gpu": ra["gpu"], "sample_sha256": ra["sample_sha256"]})
    la, lb = np.asarray(ra["losses"]), np.asarray(rb["losses"])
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
    analyses = primary_verdict(args.results)
    out = Path(args.results) / "verdict.json"
    out.write_text(json.dumps(analyses, indent=2) + "\n")
    print(json.dumps(analyses, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
