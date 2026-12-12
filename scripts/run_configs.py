"""Sweep configurations in priority order, and a loop that runs them one by one.

    python scripts/run_configs.py --group c0 --list     # print "model step precision" lines
    python scripts/run_configs.py --group c0            # run each with src/evaluate.py
    python scripts/run_configs.py --group smoke --smoke # scratch-text smoke runs
    python scripts/run_configs.py --group smoke --smoke --scratch natural

Groups, in priority order (PROGRESS.md, Phase 3): c0 (16-bit and 4-bit at C0, decides
the verdict), c0-int8, c0-4 (C0/4, all precisions), c0-16 (C0/16, all precisions).
`all` is the four in that order; `smoke` and `diag-70m` are for scratch-text runs.
Existing results files (in experiments/results/<platform>/) are skipped; a failed
configuration is reported and the loop continues. Options other than --group, --list
and --smoke are passed on to src/evaluate.py.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from matching import MODELS, checkpoints  # noqa: E402

PRECISIONS = ["fp16", "int8", "int4"]


def group(name):
    c0, c4, c16 = checkpoints("C0"), checkpoints("C0/4"), checkpoints("C0/16")
    groups = {
        "c0": [(m, c0[m], p) for p in ["fp16", "int4"] for m in MODELS],
        "c0-int8": [(m, c0[m], "int8") for m in MODELS],
        "c0-4": [(m, c4[m], p) for p in PRECISIONS for m in MODELS],
        "c0-16": [(m, c16[m], p) for p in PRECISIONS for m in MODELS],
        "smoke": [("pythia-70m", 143000, p) for p in PRECISIONS]
                 + [("pythia-2.8b", 1000, p) for p in ["fp16", "int4"]],
        "diag-70m": [("pythia-70m", 143000, p) for p in ["fp16", "int4"]],   # platform diagnostic
    }
    if name == "all":
        return groups["c0"] + groups["c0-int8"] + groups["c0-4"] + groups["c0-16"]
    return groups[name]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--group", required=True, choices=["c0", "c0-int8", "c0-4", "c0-16", "all", "smoke", "diag-70m"])
    p.add_argument("--list", action="store_true", help="print the configurations and exit")
    p.add_argument("--smoke", action="store_true", help="pass --smoke to src/evaluate.py")
    args, extra = p.parse_known_args()   # other options are passed on to src/evaluate.py
    extra = (["--smoke"] if args.smoke else []) + extra

    configs = group(args.group)
    if args.list:
        for m, s, prec in configs:
            print(m, s, prec)
        return

    from evaluate import RESULTS, detect_platform   # imported here: --list needs no torch
    failed = []
    for m, s, prec in configs:
        out = RESULTS / detect_platform() / f"{m}_step{s}_{prec}.json"
        if not args.smoke and out.exists():
            print(f"skip (exists): {out.name}", flush=True)
            continue
        cmd = [sys.executable, str(ROOT / "src" / "evaluate.py"), "--model", m, "--step", str(s), "--precision", prec]
        print("$", " ".join(cmd[1:] + extra), flush=True)
        if subprocess.run(cmd + extra).returncode != 0:
            failed.append(f"{m} step{s} {prec}")
    print(f"done: {len(configs) - len(failed)} of {len(configs)} succeeded"
          + (f"; failed: {', '.join(failed)}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
