"""Replication anchor (report section C): LAMBADA (OpenAI version), zero-shot, final checkpoint.

Separate from the pre-registered test: it uses a different dataset and never reads the
evaluation articles. Method (a) of PROGRESS.md: the LM Evaluation Harness itself, task
`lambada_openai` (lm_eval/tasks/lambada/lambada_openai.yaml: dataset EleutherAI/lambada_openai,
context = text up to the last space, target = " " + last word, metrics perplexity and acc).

    python src/anchor.py published                  # published values -> experiments/anchor/published.json
    python src/anchor.py run --model pythia-70m     # one model on Colab (needs requirements-anchor.txt)
    python src/anchor.py run --all
    python src/anchor.py run --model pythia-2.8b --step 1000   # early-step check of the weight loader
    python src/anchor.py compare                    # -> experiments/anchor/comparison.csv
    python src/anchor.py run --checkpoints          # every evaluated checkpoint not yet run
    python src/anchor.py verify                     # -> experiments/anchor/checkpoint_verification.csv
"""
import argparse
import csv
import json
import platform
import sys
import time
import urllib.request
from pathlib import Path

from matching import MODELS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "anchor"
STEP = 143000
TASK = "lambada_openai"
BATCH_SIZE = 16   # as recorded in the published evaluation files

PYTHIA_REPO = "EleutherAI/pythia"
PYTHIA_COMMIT = "a19eecb807ec2c79a39ebf18108816e6ffffc1d5"   # main on Dec 12, 2026
PUBLISHED_WARNING = ("All evaluations were run using the **to-do** commit of the language model evaluation "
                     "harness almost years ago and may not be reproducible by the current version.")


# The repository has no evals/pythia-v1/pythia-1b folder. The released EleutherAI/pythia-1b
# is the run trained in bf16 (Pythia README), evaluated under the name pythia-v1.1-1b-bf16.
PUBLISHED_NAME = {"pythia-1b": "pythia-1b-bf16"}
PUBLISHED_NOTE = ("No evals/pythia-v1/pythia-1b folder exists at this commit. The value for pythia-1b is read "
                  "from pythia-1b-bf16, the run released as EleutherAI/pythia-1b (the Pythia README states that "
                  "pythia-1b was trained in bf16); its config names pretrained=EleutherAI/pythia-v1.1-1b-bf16.")


ROW_NOTES = {"pythia-1b": "published run trained in bf16 (pythia-1b-bf16), reproduced at float16"}


def published_path(model, step=STEP):
    name = PUBLISHED_NAME.get(model, model)
    return f"evals/pythia-v1/{name}/zero-shot/{name.removeprefix('pythia-')}_step{step}.json"


# Checkpoint identity verification (README entry 5): the 15 evaluated checkpoints against the
# published zero-shot values. Acceptance, set by the author before the runs.
ACC_TOL = 0.01
LOG_PPL_TOL = 0.05
# Descriptive only (author, before the runs): steps 1,000 away from each failed bracketing check.
LOCAL_STEPS = {("pythia-70m", 36000): [35000, 37000], ("pythia-160m", 32000): [31000, 33000],
               ("pythia-160m", 8000): [7000, 9000], ("pythia-70m", 9000): []}


def published_candidates(model, step):
    """Paths that may hold the published value. Two pythia-1b-bf16 files in the zero-shot folder
    are named <size>-5shot_step<N>.json; they are used only if they record num_fewshot 0."""
    path = published_path(model, step)
    return [path, path.replace(f"_step{step}.json", f"-5shot_step{step}.json")]


def fetch_published_step(model, step):
    """Published zero-shot lambada_openai values for one step, or None if none is published."""
    import urllib.error
    for path in published_candidates(model, step):
        url = f"https://raw.githubusercontent.com/{PYTHIA_REPO}/{PYTHIA_COMMIT}/{path}"
        try:
            with urllib.request.urlopen(url, timeout=60) as f:
                d = json.load(f)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                continue
            raise
        c = d["config"]
        if c["num_fewshot"] != 0 or f"revision=step{step}" not in c["model_args"]:
            raise ValueError(f"{path}: not a zero-shot result for step {step}: {c}")
        r = d["results"][TASK]
        return {"path": path, "acc": r["acc"], "ppl": r["ppl"]}
    return None


def published_steps(model):
    """Steps with a published zero-shot file for this model at PYTHIA_COMMIT (from the folder listing)."""
    import re
    folder = published_path(model).rsplit("/", 1)[0]
    url = f"https://api.github.com/repos/{PYTHIA_REPO}/contents/{folder}?ref={PYTHIA_COMMIT}"
    with urllib.request.urlopen(url, timeout=60) as f:
        names = [x["name"] for x in json.load(f)]
    return sorted({int(m.group(1)) for n in names if (m := re.search(r"_step(\d+)\.json$", n))})


def neighbours(step, steps):
    """Nearest published steps below and above (None where missing)."""
    below = [s for s in steps if s < step]
    above = [s for s in steps if s > step]
    return (below[-1] if below else None), (above[0] if above else None)


def evaluated_checkpoints():
    from matching import BUDGETS, checkpoints
    return [(m, s) for b in BUDGETS for m, s in checkpoints(b).items()]


def result_file(model, step):
    return OUT / (f"{model}.json" if step == STEP else f"{model}_step{step}.json")


def fetch_published():
    """Read the published zero-shot lambada_openai values at a fixed commit of EleutherAI/pythia."""
    rows = {}
    for m in MODELS:
        path = published_path(m)
        url = f"https://raw.githubusercontent.com/{PYTHIA_REPO}/{PYTHIA_COMMIT}/{path}"
        with urllib.request.urlopen(url, timeout=60) as f:
            d = json.load(f)
        r = d["results"][TASK]
        rows[m] = {"path": path, "acc": r["acc"], "acc_stderr": r["acc_stderr"], "ppl": r["ppl"],
                   "ppl_stderr": r["ppl_stderr"], "config": d["config"]}
    out = {"repository": PYTHIA_REPO, "commit": PYTHIA_COMMIT, "task": TASK, "step": STEP,
           "readme_warning": PUBLISHED_WARNING, "note": PUBLISHED_NOTE, "models": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "published.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {OUT / 'published.json'}")


def run(model, step=STEP):
    """Evaluate one checkpoint with the harness at 16-bit and write experiments/anchor/<model>[_step<N>].json.

    The weights are chosen and checked by src/weights.py, as in src/evaluate.py.
    """
    import datasets
    import huggingface_hub
    import lm_eval
    import torch
    import transformers
    import weights
    from evaluate import WEIGHTS_ROOT, detect_platform, git, weights_refusal

    plan = weights.plan(model, step)
    refusal = weights_refusal(plan)
    if refusal:
        sys.exit(refusal)
    target = weights.fetch(plan, WEIGHTS_ROOT)
    if plan["layout"] == "single":   # unchanged: weights and tokenizer from the repository at stepN
        tok_revision = plan["revision"]
        source = f"pretrained={target},revision={tok_revision}"
    else:
        # A split-file folder holds weights and config only. The tokenizer comes from the
        # repository at the final step: on all 5,153 LAMBADA texts (whole text, context and
        # target) it gives the same token ids as the step-1000 files of pythia-2.8b, whose
        # tokenizer files lack the bos/eos entries the harness needs. revision applies only to
        # the tokenizer here; the model is read from the local folder.
        tok_revision = f"step{weights.FINAL_STEP}"
        source = f"pretrained={target},tokenizer={plan['repo']},revision={tok_revision}"
    start = time.time()
    res = lm_eval.simple_evaluate(
        model="hf",
        model_args=f"{source},dtype=float16",
        tasks=[TASK], num_fewshot=0, batch_size=BATCH_SIZE, device="cuda")
    r = res["results"][TASK]
    out = {
        "model": model, "step": step, "task": TASK, "num_fewshot": 0, "dtype": "float16",
        "acc": r["acc,none"], "acc_stderr": r["acc_stderr,none"],
        "ppl": r["perplexity,none"], "ppl_stderr": r["perplexity_stderr,none"],
        "n_examples": res["n-samples"][TASK]["effective"],
        "method": f"lm-eval {lm_eval.__version__}, simple_evaluate, model=hf, batch_size={BATCH_SIZE}",
        "platform": detect_platform(), "gpu": torch.cuda.get_device_name(0),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "lm_eval": lm_eval.__version__,
                     "huggingface_hub": huggingface_hub.__version__, "datasets": datasets.__version__},
        "git_commit": git("rev-parse", "HEAD").stdout.strip(),
        "weights": {k: plan[k] for k in ["repo", "revision", "commit", "layout", "files", "main_commit"]},
        "tokenizer_revision": tok_revision,
        "runtime_seconds": round(time.time() - start, 1),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    name = result_file(model, step).stem
    result_file(model, step).write_text(json.dumps(out, indent=2) + "\n")
    print(f"{name}: acc {out['acc']:.4f}, ppl {out['ppl']:.3f}, n {out['n_examples']}")


def compare():
    """One row per model: published and reproduced accuracy and perplexity, and the differences."""
    pub = json.loads((OUT / "published.json").read_text())["models"]
    rows = []
    for m in MODELS:
        p = OUT / f"{m}.json"
        if not p.exists():
            print(f"{m}: no reproduced result yet")
            continue
        r = json.loads(p.read_text())
        rows.append({"model": m, "published_acc": pub[m]["acc"], "reproduced_acc": r["acc"],
                     "diff_acc": r["acc"] - pub[m]["acc"], "published_ppl": pub[m]["ppl"],
                     "reproduced_ppl": r["ppl"], "diff_ppl": r["ppl"] - pub[m]["ppl"],
                     "n_examples": r["n_examples"], "notes": ROW_NOTES.get(m, "")})
    with open(OUT / "comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT / 'comparison.csv'} ({len(rows)} models)")


def verify():
    """One row per evaluated checkpoint: weights loaded, published and reproduced values, result.

    A checkpoint with a published zero-shot value for its own step is compared exactly
    (|acc diff| <= ACC_TOL, |ln ppl diff| <= LOG_PPL_TOL). Otherwise its accuracy and ln
    perplexity must lie between the published values at the nearest published steps below and
    above, widened by the same tolerances. Results: exact match passed/failed, bracketing
    passed/failed, not verifiable (no result, or a neighbour missing).
    """
    import math
    audit = {(r["model"], r["step"]): r for r in
             json.loads((ROOT / "experiments" / "checkpoint_audit.json").read_text())["checkpoints"]}
    rows = []
    steps_cache = {}
    for m, s in evaluated_checkpoints():
        pub = fetch_published_step(m, s)
        f = result_file(m, s)
        rep = json.loads(f.read_text()) if f.exists() else None
        files = (rep or {}).get("weights", {}).get("files") or audit[(m, s)]["files"]
        row = {"model": m, "step": s, "weight_files": " ".join(f"{n}:{h}" for n, h in files.items()),
               "reproduced_acc": rep["acc"] if rep else "", "reproduced_ppl": rep["ppl"] if rep else "",
               "published_file": "", "published_acc": "", "published_ppl": "", "diff_acc": "", "diff_log_ppl": "",
               "neighbour_below": "", "neighbour_above": "", "bracket_acc": "", "bracket_log_ppl": "",
               "bracket_miss_acc": "", "bracket_miss_log_ppl": "",
               "neighbour_below_check": "", "neighbour_above_check": "", "local_variation": "",
               "result": "", "note": ""}
        if pub is not None:
            row.update(published_file=pub["path"], published_acc=pub["acc"], published_ppl=pub["ppl"])
            if "-5shot_" in pub["path"]:
                row["note"] = "file named -5shot in the zero-shot folder; its config records num_fewshot 0 and this revision"
            if rep is None:
                row["result"] = "not verifiable"; row["note"] = "not run"
            else:
                da, dl = rep["acc"] - pub["acc"], math.log(rep["ppl"]) - math.log(pub["ppl"])
                ok = abs(da) <= ACC_TOL and abs(dl) <= LOG_PPL_TOL
                row.update(diff_acc=da, diff_log_ppl=dl, result="exact match passed" if ok else "exact match failed")
        else:
            if m not in steps_cache:
                steps_cache[m] = published_steps(m)
            lo, hi = neighbours(s, steps_cache[m])
            row.update(neighbour_below=lo if lo is not None else "missing", neighbour_above=hi if hi is not None else "missing")
            nb = [fetch_published_step(m, x) for x in (lo, hi) if x is not None]
            if rep is None or len(nb) < 2 or None in nb:
                row["result"] = "not verifiable"
                row["note"] = "not run" if rep is None else "a neighbour is missing"
            else:
                accs, lps = [x["acc"] for x in nb], [math.log(x["ppl"]) for x in nb]
                a_lo, a_hi = min(accs) - ACC_TOL, max(accs) + ACC_TOL
                p_lo, p_hi = min(lps) - LOG_PPL_TOL, max(lps) + LOG_PPL_TOL
                lp = math.log(rep["ppl"])
                ok = a_lo <= rep["acc"] <= a_hi and p_lo <= lp <= p_hi
                miss = lambda x, lo_, hi_: max(lo_ - x, x - hi_, 0.0)
                row.update(bracket_miss_acc=miss(rep["acc"], a_lo, a_hi), bracket_miss_log_ppl=miss(lp, p_lo, p_hi))
                for key, x, pubx in (("neighbour_below_check", lo, nb[0]), ("neighbour_above_check", hi, nb[1])):
                    g = result_file(m, x)
                    if g.exists():
                        r2 = json.loads(g.read_text())
                        da2, dl2 = r2["acc"] - pubx["acc"], math.log(r2["ppl"]) - math.log(pubx["ppl"])
                        ok2 = abs(da2) <= ACC_TOL and abs(dl2) <= LOG_PPL_TOL
                        row[key] = f"step{x}: exact match {'passed' if ok2 else 'failed'} (acc {da2:+.4f}, ln ppl {dl2:+.4f})"
                    else:
                        row[key] = f"step{x}: not run"
                local = []
                for x in LOCAL_STEPS.get((m, s), []):
                    g = result_file(m, x)
                    if g.exists():
                        r2 = json.loads(g.read_text())
                        local.append(f"step{x}: acc {rep['acc'] - r2['acc']:+.4f}, ln ppl {lp - math.log(r2['ppl']):+.4f}")
                    else:
                        local.append(f"step{x}: not run")
                row["local_variation"] = "; ".join(local) if local else "none requested"
                row.update(bracket_acc=f"[{a_lo:.4f}, {a_hi:.4f}]", bracket_log_ppl=f"[{p_lo:.4f}, {p_hi:.4f}]",
                           result="bracketing passed" if ok else "bracketing failed",
                           note=f"neighbours acc {accs[0]:.4f}/{accs[1]:.4f}, ln ppl {lps[0]:.4f}/{lps[1]:.4f}; reproduced ln ppl {lp:.4f}")
        rows.append(row)
    with open(OUT / "checkpoint_verification.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r["model"], r["step"], r["result"], r["diff_acc"], r["diff_log_ppl"], r["note"])
    print(f"wrote {OUT / 'checkpoint_verification.csv'}")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("published")
    r = sub.add_parser("run")
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--model", choices=MODELS)
    g.add_argument("--all", action="store_true")
    g.add_argument("--checkpoints", action="store_true",
                   help="every evaluated checkpoint without a result file yet")
    r.add_argument("--step", type=int, default=STEP, help="checkpoint (default: final)")
    sub.add_parser("compare")
    sub.add_parser("verify")
    args = p.parse_args()
    if args.cmd == "published":
        fetch_published()
    elif args.cmd == "run" and args.checkpoints:
        for m, s in evaluated_checkpoints():
            if not result_file(m, s).exists():
                run(m, s)
    elif args.cmd == "run":
        for m in (MODELS if args.all else [args.model]):
            run(m, args.step)
    elif args.cmd == "verify":
        verify()
    else:
        compare()


if __name__ == "__main__":
    sys.exit(main())
