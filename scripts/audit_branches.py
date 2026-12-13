"""Audit every branch of the five Pythia repositories, from Hub metadata only (no GPU, no dataset).

    python scripts/audit_branches.py      # prints a summary, writes experiments/branch_audit.json

For each model it reads the safetensors sha256 values of every branch and checks that the
files chosen for each evaluated checkpoint (experiments/checkpoint_audit.json) appear in no
other branch of that repository; the only allowed exception is a final-step file that is also
on main. It also counts, per model, the branches that hold a weight file identical to main's,
to document the extent of the defect of README entry 5. Exits non-zero if a check fails.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from matching import MODELS  # noqa: E402
import weights  # noqa: E402

AUDIT = ROOT / "experiments" / "checkpoint_audit.json"
OUT = ROOT / "experiments" / "branch_audit.json"


def branch_hashes(api, model, branch):
    _, files = weights.branch_files(model, branch, api)
    return branch, {n: h for n, h in files.items() if h and n.endswith(".safetensors")}


def main():
    from huggingface_hub import HfApi
    api = HfApi()
    chosen = json.loads(AUDIT.read_text())["checkpoints"]
    report, failures = {}, []
    for m in MODELS:
        repo = weights.REPO.format(model=m)
        branches = sorted(b.name for b in api.list_repo_refs(repo).branches)
        with ThreadPoolExecutor(8) as pool:
            hashes = dict(pool.map(lambda b: branch_hashes(api, m, b), branches))
        main_set = set(hashes["main"].values())
        with_main = sorted((b for b in branches if b != "main" and set(hashes[b].values()) & main_set),
                           key=lambda b: int(b[4:]) if b.startswith("step") else -1)
        checks = []
        for c in (c for c in chosen if c["model"] == m):
            own = f"step{c['step']}"
            elsewhere = sorted(b for b in branches if b != own and set(hashes[b].values()) & set(c["files"].values()))
            allowed = {"main"} if c["step"] == weights.FINAL_STEP else set()
            unexpected = [b for b in elsewhere if b not in allowed]
            if unexpected:
                failures.append(f"{m} {own}: chosen files also in {unexpected}")
            checks.append({"step": c["step"], "files": c["files"], "also_in": elsewhere, "unique": not unexpected})
        report[m] = {"branches": len(branches), "main_files": hashes["main"],
                     "branches_with_main_weights": len(with_main), "which": with_main, "checkpoints": checks}
        print(f"{m:12} branches {len(branches):4}  holding main's weights: {len(with_main):4}"
              f"  ({with_main[0] if with_main else '-'} .. {with_main[-1] if with_main else '-'})"
              f"  evaluated checkpoints unique: {all(x['unique'] for x in checks)}")
        for x in checks:
            print(f"    step{x['step']:<7} also in: {x['also_in'] or 'none'}")
    OUT.write_text(json.dumps({"models": report, "failures": failures}, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    if failures:
        print("FAILED:\n  " + "\n  ".join(failures))
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
