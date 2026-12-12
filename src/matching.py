"""Compute-matched Pythia checkpoints (PREREGISTRATION.md, section 3).

For budget C0/f the target step of a model is
    143,000 * N(pythia-70m) / N(model) / f,
and the checkpoint used is the available step closest to the target.

Run `python src/matching.py` to print the tables of sections 3 and 6.
"""

MODELS = ["pythia-70m", "pythia-160m", "pythia-410m", "pythia-1b", "pythia-2.8b"]

# Non-embedding parameter counts, computed from the loaded weights (protocol, section 2).
N = {
    "pythia-70m": 18_915_328,
    "pythia-160m": 85_056_000,
    "pythia-410m": 302_311_424,
    "pythia-1b": 805_736_448,
    "pythia-2.8b": 2_517_652_480,
}

TOKENS_PER_STEP = 2_097_152
FULL_RUN_STEPS = 143_000

# Released checkpoints: 0, 1, 2, 4, ..., 512, then every 1,000 up to 143,000.
AVAILABLE_STEPS = [0] + [2**k for k in range(10)] + list(range(1000, 143_001, 1000))

BUDGETS = {"C0": 1, "C0/4": 4, "C0/16": 16}


def target_step(model, f=1):
    """Step at which `model` has used the training compute of budget C0/f."""
    return FULL_RUN_STEPS * N["pythia-70m"] / N[model] / f


def matched_step(model, f=1):
    """Available checkpoint step closest to the target step."""
    target = target_step(model, f)
    return min(AVAILABLE_STEPS, key=lambda s: abs(s - target))


def compute(model, step):
    """Training compute C = 6 N D in FLOPs."""
    return 6 * N[model] * step * TOKENS_PER_STEP


def table(f=1):
    """Rows of (model, N, target step, matched step, actual/target compute)."""
    rows = []
    for m in MODELS:
        t = target_step(m, f)
        s = matched_step(m, f)
        rows.append((m, N[m], t, s, s / t))
    return rows


def checkpoints(budget="C0"):
    """{model: step} for one budget name ("C0", "C0/4" or "C0/16")."""
    return {m: matched_step(m, BUDGETS[budget]) for m in MODELS}


if __name__ == "__main__":
    print(f"Primary budget C0 = {compute('pythia-70m', FULL_RUN_STEPS):.2e} FLOPs\n")
    for name, f in BUDGETS.items():
        print(f"Budget {name}")
        print(f"{'model':<12} {'N (non-embedding)':>18} {'target step':>12} {'checkpoint':>12} {'actual/target':>14}")
        for m, n, t, s, r in table(f):
            print(f"{m:<12} {n:>18,} {t:>12,.0f} {'step' + str(s):>12} {r:>14.2f}")
        print()
