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


def published_path(model):
    name = PUBLISHED_NAME.get(model, model)
    return f"evals/pythia-v1/{name}/zero-shot/{name.removeprefix('pythia-')}_step{STEP}.json"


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
    name = model if step == STEP else f"{model}_step{step}"
    (OUT / f"{name}.json").write_text(json.dumps(out, indent=2) + "\n")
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


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("published")
    r = sub.add_parser("run")
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--model", choices=MODELS)
    g.add_argument("--all", action="store_true")
    r.add_argument("--step", type=int, default=STEP, help="checkpoint (default: final)")
    sub.add_parser("compare")
    args = p.parse_args()
    if args.cmd == "published":
        fetch_published()
    elif args.cmd == "run":
        for m in (MODELS if args.all else [args.model]):
            run(m, args.step)
    else:
        compare()


if __name__ == "__main__":
    sys.exit(main())
