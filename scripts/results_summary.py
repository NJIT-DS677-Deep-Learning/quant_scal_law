"""Write report/assets/results_summary.md from the committed results files.

    python scripts/results_summary.py

Reads experiments/results/wulver/ (all tables unless stated) and experiments/results/colab/
(platform comparison), the job logs in experiments/wulver/logs/, and each model's config.json
from the Hugging Face Hub. The robustness check of protocol section 8 reads the BBC parquet
file to rebuild the evaluated texts; no article text is written. Everything except the verdict
at C0 is descriptive and cannot change the verdict.
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import analysis  # noqa: E402
import data  # noqa: E402
from matching import MODELS, N, checkpoints  # noqa: E402

WULVER = ROOT / "experiments" / "results" / "wulver"
COLAB = ROOT / "experiments" / "results" / "colab"
LOGS = ROOT / "experiments" / "wulver" / "logs"
OUT = ROOT / "report" / "assets" / "results_summary.md"
BUDGETS = ["C0", "C0/4", "C0/16"]
PRECISIONS = ["fp16", "int8", "int4"]
LABEL = {"fp16": "16-bit", "int8": "8-bit", "int4": "4-bit"}
FIRST_JOB_V2 = 1775102            # first job of the re-run at 1c9ef2d
SIM_THRESHOLD = 0.5               # protocol section 8


def load(folder, m, s, p):
    return json.loads((folder / f"{m}_step{s}_{p}.json").read_text())


def losses(folder, m, s, p):
    return np.asarray(load(folder, m, s, p)["losses"], dtype=np.float64)


def interval(d):
    mean, lo, hi = analysis.paired_interval(d)
    return f"{mean:+.4f} [{lo:+.4f}, {hi:+.4f}]", (lo, hi)


def short(m):
    return m.replace("pythia-", "")


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def section_a():
    rows = []
    for b in BUDGETS:
        for m, s in checkpoints(b).items():
            base = load(WULVER, m, s, "fp16")["mean_loss"]
            for p in PRECISIONS:
                r = load(WULVER, m, s, p)
                pen = "" if p == "fp16" else f"{r['mean_loss'] - base:+.4f}"
                rows.append([b, short(m), s, LABEL[p], f"{r['mean_loss']:.4f}", f"{math.exp(r['mean_loss']):.2f}",
                             pen, f"{r['peak_memory_gb']['inference']:.2f}"])
    return table(["Budget", "Model", "Step", "Precision", "Mean loss", "Perplexity", "Penalty vs 16-bit",
                  "Peak inference memory (GB)"], rows)


def comparison(folder, budget, precision):
    """A and B from the 16-bit means (as in section 5), d at the given precision."""
    steps = checkpoints(budget)
    fp16 = {m: load(folder, m, steps[m], "fp16")["mean_loss"] for m in MODELS}
    a = min(MODELS, key=lambda m: fp16[m])
    if a == MODELS[-1]:
        return a, None, None, None
    b = MODELS[MODELS.index(a) + 1]
    d = losses(folder, a, steps[a], precision) - losses(folder, b, steps[b], precision)
    text, (lo, hi) = interval(d)
    return a, b, text, analysis.verdict_from_interval(lo, hi)


def section_b():
    rows = []
    verdict = json.loads((WULVER / "verdict.json").read_text())[-1]
    rows.append(["C0 (primary)", "4-bit", short(verdict["A"]), short(verdict["B"]),
                 f"{verdict['mean_d']:+.4f} [{verdict['ci95'][0]:+.4f}, {verdict['ci95'][1]:+.4f}]",
                 verdict["verdict"] + " (the verdict)"])
    for b, p in [("C0", "int8"), ("C0/4", "int4"), ("C0/4", "int8"), ("C0/16", "int4"), ("C0/16", "int8")]:
        a, bb, text, v = comparison(WULVER, b, p)
        if bb is None:
            rows.append([f"{b} (exploratory)", LABEL[p], short(a), "none (A is the largest model)", "", ""])
        else:
            rows.append([f"{b} (exploratory)", LABEL[p], short(a), short(bb), text, f"would read: {v}"])
    return table(["Budget", "Precision of d", "A", "B", "Mean d [95% interval]", "Reading"], rows)


def section_c():
    steps = checkpoints("C0")
    rows = []
    pen4 = {}
    for m in MODELS:
        f16 = losses(WULVER, m, steps[m], "fp16")
        p8 = losses(WULVER, m, steps[m], "int8") - f16
        p4 = losses(WULVER, m, steps[m], "int4") - f16
        pen4[m] = p4
        rows.append([short(m), f"{N[m]:,}", f"{math.log10(N[m]):.2f}", f"{p8.mean():+.4f}", f"{p4.mean():+.4f}"])
    v = json.loads((WULVER / "verdict.json").read_text())[-1]
    a, b = v["A"], v["B"]
    text, _ = interval(pen4[a] - pen4[b])
    return (table(["Model", "N", "log10 N", "8-bit penalty", "4-bit penalty"], rows)
            + f"\n\nPaired difference in 4-bit penalty, A ({short(a)}) minus B ({short(b)}), per document: "
            + f"mean {text} (n = 1000).")


def unique_articles():
    """Steps 1 to 4 of protocol section 4, as in src/data.py.build_sample (evaluated texts kept)."""
    raw, tok = data.read_articles(), data.tokenizer()
    df = raw[raw["content"].fillna("").str.strip() != ""].copy()
    ids = tok(df["content"].tolist(), add_special_tokens=False)["input_ids"]
    df["ids"] = ids
    long = df[[len(x) >= data.SEQ_LEN for x in ids]].copy()
    long["seen"] = [tok.decode(x[:data.SEQ_LEN]) for x in long["ids"]]
    unique = long.sort_index().drop_duplicates("seen")
    assert len(unique) == data.EXPECTED["unique"], len(unique)
    return unique


def section_d():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    unique = unique_articles()
    ids_file = pd.read_csv(data.SAMPLE_IDS)
    redraw = unique.sample(n=data.SAMPLE_SIZE, random_state=data.SEED)
    assert list(redraw.index) == list(ids_file["row"]), "rebuilt sample differs from sample_ids.csv"
    vec = TfidfVectorizer(stop_words="english", min_df=2).fit(unique["seen"])
    with_neighbour = int(((cosine_similarity(vec.transform(unique["seen"])) >= SIM_THRESHOLD).sum(axis=1) > 1).sum())
    x = vec.transform(unique.loc[ids_file["row"], "seen"])
    sim = cosine_similarity(x)
    keep = []
    for i in range(len(ids_file)):          # sample order
        if not keep or sim[i, keep].max() < SIM_THRESHOLD:
            keep.append(i)
    v = json.loads((WULVER / "verdict.json").read_text())[-1]
    steps = checkpoints("C0")
    d = losses(WULVER, v["A"], steps[v["A"]], "int4") - losses(WULVER, v["B"], steps[v["B"]], "int4")
    text, (lo, hi) = interval(d[keep])
    return (f"Unique articles with a neighbour at cosine similarity >= {SIM_THRESHOLD}: {with_neighbour} of "
            f"{len(unique)}. Sample rebuilt from the parquet file and checked identical to "
            f"`experiments/sample_ids.csv`. Articles kept after removal in sample order: **{len(keep)} of 1000**. "
            f"Primary comparison on the kept articles (A {short(v['A'])}, B {short(v['B'])}, 4-bit): mean d "
            f"{text}; reading: {analysis.verdict_from_interval(lo, hi)}.")


def section_e():
    steps = checkpoints("C0")
    rows = []
    for p in ["fp16", "int4"]:
        for m in MODELS:
            w, c = losses(WULVER, m, steps[m], p), losses(COLAB, m, steps[m], p)
            diff = c - w
            rows.append([short(m), LABEL[p], f"{w.mean():.4f}", f"{c.mean():.4f}", f"{diff.mean():+.4f}",
                         f"{diff.std(ddof=1):.4f}", f"{np.abs(diff).max():.4f}"])
    res = analysis.analyse_budget(str(COLAB), "C0")
    colab = (f"Verdict computed from the Colab set (exploratory; the Wulver set decides): A {short(res['A'])}, "
             f"B {short(res.get('B', ''))}, mean d {res['mean_d']:+.4f} [{res['ci95'][0]:+.4f}, {res['ci95'][1]:+.4f}], "
             f"**{res['verdict']}**. Colab: {load(COLAB, 'pythia-70m', 143000, 'fp16')['gpu']}, torch "
             f"{load(COLAB, 'pythia-70m', 143000, 'fp16')['versions']['torch']}; Wulver: "
             f"{load(WULVER, 'pythia-70m', 143000, 'fp16')['gpu']}, torch "
             f"{load(WULVER, 'pythia-70m', 143000, 'fp16')['versions']['torch']}; both at git commit 1c9ef2d.")
    return table(["Model", "Precision", "Wulver mean", "Colab mean", "Colab - Wulver", "SD of per-document difference",
                  "Largest absolute per-document difference"], rows) + "\n\n" + colab


def section_f():
    steps = checkpoints("C0")
    v = json.loads((WULVER / "verdict.json").read_text())[-1]
    rows = []
    for m in (v["A"], v["B"]):
        rows.append([short(m)] + [f"{load(WULVER, m, steps[m], p)['peak_memory_gb']['inference']:.2f}" for p in PRECISIONS])
    t = table(["Model (C0)", "16-bit (GB)", "8-bit (GB)", "4-bit (GB)"], rows)
    configs = [(load(WULVER, m, steps[m], p), m, p) for m in MODELS for p in PRECISIONS]
    lines = []
    for limit in (2, 4):
        ok = [(r["mean_loss"], m, p, r["peak_memory_gb"]["inference"]) for r, m, p in configs
              if r["peak_memory_gb"]["inference"] < limit]
        loss, m, p, mem = min(ok)
        lines.append(f"- Under {limit} GB of peak inference memory, the lowest-loss C0 configuration is "
                     f"{short(m)} at {LABEL[p]}: mean loss {loss:.4f}, {mem:.2f} GB.")
    return t + "\n\n" + "\n".join(lines)


def section_g():
    from huggingface_hub import hf_hub_download
    rows = []
    for m in MODELS:
        c = json.loads(Path(hf_hub_download(f"EleutherAI/{m}", "config.json")).read_text())
        rows.append([short(m), f"{N[m]:,}", c["num_hidden_layers"], c["hidden_size"], c["num_attention_heads"]])
    return table(["Model", "Non-embedding parameters N", "Layers", "Hidden size", "Attention heads"], rows)


def section_h():
    name = re.compile(r"^qsl_(pythia-[^_]+)_(\d+)_(fp16|int8|int4)\.(\d+)\.out$")
    v2 = [f for f in LOGS.iterdir() if (mm := name.match(f.name)) and int(mm.group(4)) >= FIRST_JOB_V2]
    v1 = [f for f in LOGS.iterdir() if (mm := name.match(f.name)) and int(mm.group(4)) < FIRST_JOB_V2]
    wrong = sum("refused: GPU is" in f.read_text(errors="replace") for f in v2)
    wrong_v1 = sum("refused: GPU is" in f.read_text(errors="replace") for f in v1)
    secs = [load(WULVER, m, s, p) for b in BUDGETS for m, s in checkpoints(b).items() for p in PRECISIONS]
    total = sum(r["load_seconds"] + r["eval_seconds"] for r in secs)
    evals = sum(r["eval_seconds"] for r in secs)
    colab = [load(COLAB, m, s, p) for m, s in checkpoints("C0").items() for p in ("fp16", "int4")]
    ctotal = sum(r["load_seconds"] + r["eval_seconds"] for r in colab)
    return (f"- Re-run at `1c9ef2d` (the results above): {len(v2)} Wulver evaluation jobs for 45 configurations; "
            f"{wrong} of them exited at once on a wrong GPU slice and were resubmitted (at most 3 attempts for one "
            f"configuration).\n"
            f"- GPU time of the 45 successful runs (model loading plus evaluation, from the results files): "
            f"{total / 60:.1f} minutes, of which evaluation {evals / 60:.1f} minutes. Wrong-slice jobs exit before "
            f"loading a model and are not counted.\n"
            f"- Colab repeat of C0 (10 configurations, Tesla T4): {ctotal / 60:.1f} minutes.\n"
            f"- Superseded first sweep at `eval-v1`: {len(v1)} evaluation jobs, {wrong_v1} wrong-slice resubmissions "
            f"(results in `experiments/results/wulver/superseded/`).")


def main():
    v = json.loads((WULVER / "verdict.json").read_text())[-1]
    parts = [
        "# Results summary",
        f"Generated by `scripts/results_summary.py` from the committed results files. Wulver results at git commit "
        f"`1c9ef2d` (A100 MIG 2g.10gb slice) unless stated. Loss is the mean cross-entropy in nats per token over "
        f"the 511 predicted tokens of each of the 1,000 articles; perplexity is exp(mean loss). Penalties are "
        f"differences against 16-bit for the same checkpoint. d = loss of A minus loss of B, per article.",
        f"**Verdict (protocol section 5, budget C0): {v['verdict']}.** A = {v['A']}, B = {v['B']}; mean d at 4-bit "
        f"{v['mean_d']:+.4f}, 95% interval [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}], n = {v['n']}. Everything "
        f"below other than this line is descriptive and cannot change the verdict.",
        "## a. Mean loss for all 45 configurations", section_a(),
        "## b. Comparisons at the other budgets and at 8-bit (exploratory)",
        "A and B are chosen from the 16-bit means of each budget, as in section 5. These comparisons are not "
        "fallbacks (C0 gave a verdict) and are reported as exploratory.", section_b(),
        "## c. Quantization penalty by model at C0", section_c(),
        "## d. Robustness to same-story clustering (protocol section 8, exploratory)", section_d(),
        "## e. Wulver against Colab at C0 (exploratory)",
        "Per-document difference = Colab loss minus Wulver loss for the same article.", section_e(),
        "## f. Memory", "Peak GPU memory during the loss computation (model loading measured separately).",
        section_f(),
        "## g. Architecture (from each model's config.json)", section_g(),
        "## h. Counts", section_h(),
        "## Not performed",
        "- The fitted optimum (parabola in log N at each precision, protocol section 8) was not performed.\n"
        "- The run-to-run variance analysis with PolyPythias seeds (protocol section 8) was not performed.",
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n\n".join(parts) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
