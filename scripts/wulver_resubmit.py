"""Resubmit Wulver evaluation jobs that exited because they were given the wrong GPU slice.

Run on a Wulver login node from the clone (scripts/wulver_resubmit.sh does this from WSL).
src/evaluate.py exits with code 3 when the GPU is not a MIG 2g.10gb slice (README,
"Clarifications after the freeze", entry 3). A configuration is skipped while a job for it
is queued or running, or once its results file exists. After 5 wrong-slice attempts it is
not resubmitted and is reported for the author. Jobs that failed for any other reason are
reported and never resubmitted. Jobs are named qsl_<model>_<step>_<precision> by
scripts/wulver_submit.sh; smoke jobs (qsl_smoke_...) are ignored.
"""
import subprocess
from collections import defaultdict
from pathlib import Path

MAX_ATTEMPTS = 5
WRONG_SLICE = "3:0"   # sacct ExitCode for exit status 3
RESULTS = Path("experiments/results/wulver")


def decide(sacct_lines, queued, has_result):
    """Return [(job name, action, message)] with action "resubmit", "report" or "skip".

    sacct_lines: "JobID|JobName|State|ExitCode" lines; queued: names of queued or running
    jobs; has_result(model, step, precision) tells whether the results file exists.
    """
    jobs = defaultdict(list)
    for line in sacct_lines:
        jid, name, state, code = line.split("|")
        if name.startswith("qsl_") and not name.startswith("qsl_smoke_") and name.count("_") == 3:
            jobs[name].append((int(jid), state, code))
    actions = []
    for name, runs in sorted(jobs.items()):
        _, model, step, precision = name.split("_")
        if name in queued or has_result(model, step, precision):
            actions.append((name, "skip", "queued, running or done"))
            continue
        last_id, last_state, last_code = max(runs)
        attempts = sum(code == WRONG_SLICE for _, _, code in runs)
        if last_code != WRONG_SLICE:
            actions.append((name, "report", f"last job {last_id} ended {last_state} (exit {last_code}); not resubmitted"))
        elif attempts >= MAX_ATTEMPTS:
            actions.append((name, "report", f"{attempts} wrong-slice attempts; not resubmitted, tell the author"))
        else:
            actions.append((name, "resubmit", f"wrong slice in job {last_id} (attempt {attempts})"))
    return actions


def main():
    sacct = subprocess.run(["sacct", "-n", "-P", "-X", "-S", "now-7days", "-o", "JobID,JobName,State,ExitCode"],
                           capture_output=True, text=True, check=True).stdout.splitlines()
    queued = set(subprocess.run(["squeue", "-h", "--me", "-o", "%j"],
                                capture_output=True, text=True, check=True).stdout.split())
    has_result = lambda m, s, p: (RESULTS / f"{m}_step{s}_{p}.json").exists()
    for name, action, message in decide(sacct, queued, has_result):
        if action == "resubmit":
            _, model, step, precision = name.split("_")
            jid = subprocess.run(["sbatch", "--parsable", f"--job-name={name}", "experiments/wulver/eval.sbatch",
                                  model, step, precision], capture_output=True, text=True, check=True).stdout.strip()
            message += f"; resubmitted as {jid}"
        if action != "skip":
            print(f"{name}: {message}")
    print("resubmission check done")


if __name__ == "__main__":
    main()
