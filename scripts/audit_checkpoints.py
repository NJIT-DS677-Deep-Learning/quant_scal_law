"""Audit the weight files of the 15 evaluated checkpoints, from Hub metadata only.

    python scripts/audit_checkpoints.py      # prints a table, writes experiments/checkpoint_audit.json

For every checkpoint it lists the files the loader of src/weights.py chooses and their
sha256, and the file that from_pretrained chose at eval-v1 (model.safetensors whenever the
branch holds one). It checks that
- no non-final checkpoint loads a weight file identical to one on main;
- the checkpoints of one model share no weight file;
- where the branch holds a single weight file, the loader still loads that file, so those
  configurations are unchanged from eval-v1.
Exits non-zero if a check fails. Reads nothing from the evaluation dataset.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from matching import BUDGETS, MODELS, checkpoints  # noqa: E402
import weights  # noqa: E402

OUT = ROOT / "experiments" / "checkpoint_audit.json"


def main():
    from huggingface_hub import HfApi
    api = HfApi()
    rows, failures = [], []
    for budget in BUDGETS:
        for m, step in checkpoints(budget).items():
            commit, files = weights.branch_files(m, f"step{step}", api)
            _, main_files = weights.branch_files(m, "main", api)
            layout, chosen = weights.choose(files, main_files)
            v1 = {weights.SINGLE: files[weights.SINGLE]} if weights.SINGLE in files else None
            rows.append({"budget": budget, "model": m, "step": step, "commit": commit, "layout": layout,
                         "files": chosen, "eval_v1_files": v1,
                         "main_files": {n: h for n, h in main_files.items() if n.endswith(".safetensors")},
                         "same_as_main": weights.same_as_main(step, chosen, main_files),
                         "eval_v1_same_as_main": bool(v1) and weights.same_as_main(step, v1, main_files),
                         "unchanged_from_eval_v1": chosen == v1})
    for r in rows:
        tag = f"{r['model']} step{r['step']}"
        if r["same_as_main"]:
            failures.append(f"{tag}: chosen weights identical to main")
        if r["layout"] == "single" and not r["unchanged_from_eval_v1"]:
            failures.append(f"{tag}: single-file checkpoint not loaded as at eval-v1")
        others = [o for o in rows if o["model"] == r["model"] and o["step"] != r["step"]]
        for o in others:
            if set(r["files"].values()) & set(o["files"].values()):
                failures.append(f"{tag}: shares a weight file with step{o['step']}")
        r["distinct_from_other_steps"] = not any(set(r["files"].values()) & set(o["files"].values()) for o in others)

    print(f"{'budget':6} {'model':12} {'step':>7} {'layout':8} {'files (sha256, first 12)':58} "
          f"{'=main':5} {'v1=main':7} {'unchanged':9} {'distinct':8}")
    for r in rows:
        f = ", ".join(f"{n.replace('.safetensors', '')}:{h[:12]}" for n, h in r["files"].items())
        print(f"{r['budget']:6} {r['model']:12} {r['step']:>7} {r['layout']:8} {f:58} "
              f"{str(r['same_as_main']):5} {str(r['eval_v1_same_as_main']):7} "
              f"{str(r['unchanged_from_eval_v1']):9} {str(r['distinct_from_other_steps']):8}")
    OUT.write_text(json.dumps({"checkpoints": rows, "failures": failures}, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    if failures:
        print("FAILED:\n  " + "\n  ".join(failures))
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
