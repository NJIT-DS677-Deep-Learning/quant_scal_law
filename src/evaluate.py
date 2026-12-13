"""Evaluate one configuration (model, checkpoint, precision) on the 1,000-document sample.

    python src/evaluate.py --model pythia-70m --step 143000 --precision int4
    python src/evaluate.py --model pythia-70m --step 143000 --precision int4 --smoke
    python src/evaluate.py --model pythia-70m --step 143000 --precision int4 --smoke --scratch natural

With --smoke, only scratch text is evaluated and nothing is written: either one
repeated sentence (default) or the first four 512-token chunks of the original prose
in tests/fixtures/scratch_natural.txt. --batch-size is accepted only with --smoke, for
diagnostics; evaluation runs always use batch 1. Without
--smoke, the run is refused unless the git tag eval-v2 exists, HEAD is that tag or a
descendant of it, and tracked files are unmodified (PREREGISTRATION.md, section 9; eval-v2
replaces eval-v1 after the checkpoint defect of README entry 5).
Every run, smoke or not, loads the weight files chosen by src/weights.py and is refused if a
non-final step would load weights identical to the final model's on main.
Output: experiments/results/<platform>/<model>_step<N>_<precision>.json, where <platform>
is wulver or colab, so that results from different platforms never share a folder.
"""
import argparse
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import data
import weights
from matching import MODELS

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"
EVAL_TAG = "eval-v2"

# On Wulver every evaluation run uses one GPU slice type (README, "Clarifications after
# the freeze", entry 3). A job given another slice exits with EXIT_WRONG_SLICE before
# loading anything, and scripts/wulver_resubmit.sh submits it again.
WULVER_GPU = "MIG 2g.10gb"
EXIT_WRONG_SLICE = 3
EXIT_NONFINITE = 4
EXIT_SAME_AS_MAIN = 5   # a non-final step would load the final model's weights (README entry 5)
WEIGHTS_ROOT = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "qsl_weights"

# One document per forward pass for every configuration. The fp16 kernels give slightly
# different losses at different batch shapes; a fixed batch of 1 removes that effect and
# reproduces the reference values of the inspection notebook.
BATCH_SIZE = 1

SCRATCH = ("The committee met on a wet Tuesday to decide how the old harbour "
           "should be repaired, and nobody agreed about the cost of the stone. ") * 60
SCRATCH_NATURAL = ROOT / "tests" / "fixtures" / "scratch_natural.txt"
NATURAL_CHUNKS = 4


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)


def check_eval_tag():
    """Refuse to evaluate on the dataset unless the code is at or after the EVAL_TAG tag."""
    if git("rev-parse", "-q", "--verify", f"refs/tags/{EVAL_TAG}").returncode != 0:
        sys.exit(f"refused: git tag {EVAL_TAG} does not exist; use --smoke for development runs")
    if git("merge-base", "--is-ancestor", EVAL_TAG, "HEAD").returncode != 0:
        sys.exit(f"refused: HEAD is not {EVAL_TAG} or a descendant of it")
    if git("status", "--porcelain", "--untracked-files=no").stdout.strip():
        sys.exit("refused: tracked files have uncommitted changes")


def load_model(plan, precision):
    """Load one Pythia checkpoint with the settings of PREREGISTRATION.md, section 2.

    The weight files are those chosen in plan (src/weights.py): a single file is loaded from
    the Hub with revision=stepN as at eval-v1; split files from a folder that holds only them.
    """
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    target = weights.fetch(plan, WEIGHTS_ROOT)
    kw = dict(device_map={"": 0})
    if plan["layout"] == "single":
        kw["revision"] = plan["revision"]
    if precision == "fp16":
        kw["dtype"] = torch.float16
    elif precision == "int8":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif precision == "int4":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=False, bnb_4bit_compute_dtype=torch.float16)
    return AutoModelForCausalLM.from_pretrained(target, **kw).eval()


@torch.no_grad()
def document_losses(model, ids, batch_size):
    """Mean cross-entropy over the 511 predicted tokens of each row of ids (float32 logits)."""
    out = []
    for i in range(0, len(ids), batch_size):
        x = torch.as_tensor(ids[i:i + batch_size], device="cuda")
        logits = model(x).logits[:, :-1].float()
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="none")
        out.append(ce.view(x.size(0), -1).mean(dim=1).cpu())
    return torch.cat(out).double().numpy()


def gpu_refusal(platform_name, gpu_name, smoke):
    """Reason to refuse a run on this GPU, or None. Smoke runs are exempt."""
    if smoke or platform_name != "wulver" or WULVER_GPU in gpu_name:
        return None
    return f"refused: GPU is '{gpu_name}'; evaluation runs on Wulver require '{WULVER_GPU}'"


def weights_refusal(plan):
    """Reason to refuse loading these weights, or None (applies to smoke runs too)."""
    if plan["same_as_main"]:
        return (f"refused: {plan['repo']} {plan['revision']} would load weights identical to main "
                f"(the final model): {sorted(plan['files'])}")
    return None


def nonfinite_positions(losses):
    """Sample positions (0-based) whose loss is NaN or infinite."""
    return [int(i) for i in np.flatnonzero(~np.isfinite(losses))]


def detect_platform():
    if "COLAB_RELEASE_TAG" in os.environ:
        return "colab"
    if "SLURM_JOB_ID" in os.environ:
        return "wulver"
    return socket.gethostname()


def metadata(args):
    import accelerate, bitsandbytes, transformers
    return {
        "model": args.model, "step": args.step, "precision": args.precision,
        "platform": detect_platform(), "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "gpu": torch.cuda.get_device_name(0),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "cuda": torch.version.cuda, "transformers": transformers.__version__,
                     "bitsandbytes": bitsandbytes.__version__, "accelerate": accelerate.__version__},
        "git_commit": git("rev-parse", "HEAD").stdout.strip(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--step", required=True, type=int)
    p.add_argument("--precision", required=True, choices=["fp16", "int8", "int4"])
    p.add_argument("--smoke", action="store_true", help="evaluate scratch text only; write nothing")
    p.add_argument("--scratch", choices=["repeated", "natural"], default="repeated",
                   help="scratch text for --smoke")
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="--smoke diagnostics only")
    args = p.parse_args()
    if not args.smoke and (args.scratch != "repeated" or args.batch_size != BATCH_SIZE):
        p.error("--scratch and --batch-size are accepted only with --smoke")

    out_path = RESULTS / detect_platform() / f"{args.model}_step{args.step}_{args.precision}.json"
    if not args.smoke:
        check_eval_tag()
        if out_path.exists():
            sys.exit(f"refused: {out_path} already exists")
    assert torch.cuda.is_available(), "a CUDA GPU is required"
    refusal = gpu_refusal(detect_platform(), torch.cuda.get_device_name(0), args.smoke)
    if refusal:
        print(refusal, flush=True)
        sys.exit(EXIT_WRONG_SLICE)
    plan = weights.plan(args.model, args.step)
    refusal = weights_refusal(plan)
    if refusal:
        print(refusal, flush=True)
        sys.exit(EXIT_SAME_AS_MAIN)

    tok = data.tokenizer()
    if args.smoke and args.scratch == "repeated":
        ids = np.array([tok(SCRATCH, add_special_tokens=False)["input_ids"][:data.SEQ_LEN]], dtype=np.int64)
    elif args.smoke:
        text = tok(SCRATCH_NATURAL.read_text(), add_special_tokens=False)["input_ids"]
        n = data.SEQ_LEN
        ids = np.array([text[i * n:(i + 1) * n] for i in range(NATURAL_CHUNKS)], dtype=np.int64)
    else:
        ids = data.load_sample(tok)
    assert ids.shape[1] == data.SEQ_LEN

    start = time.time()
    torch.cuda.reset_peak_memory_stats()
    model = load_model(plan, args.precision)
    load_seconds = time.time() - start
    load_peak = torch.cuda.max_memory_allocated()

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    losses = document_losses(model, ids, args.batch_size)
    torch.cuda.synchronize()
    eval_seconds = time.time() - t0
    infer_peak = torch.cuda.max_memory_allocated()

    bad = nonfinite_positions(losses)
    if bad:   # a technical failure (README, "Clarifications after the freeze", entry 4)
        print(f"failed: {len(bad)} non-finite document losses at sample positions {bad}; nothing written", flush=True)
        sys.exit(EXIT_NONFINITE)

    result = metadata(args)
    result.update({
        "batch_size": args.batch_size,
        "smoke": args.smoke,
        "n_docs": len(losses),
        "load_seconds": round(load_seconds, 1), "eval_seconds": round(eval_seconds, 1),
        "peak_memory_gb": {"load": round(load_peak / 2**30, 3), "inference": round(infer_peak / 2**30, 3)},
        "mean_loss": float(losses.mean()),
        "weights": {k: plan[k] for k in ["repo", "revision", "commit", "layout", "files", "main_commit"]},
    })

    if args.smoke:
        result["scratch"] = args.scratch
        result["chunk_losses"] = losses.tolist()
        print(json.dumps(result, indent=2))
        return

    result["sample_sha256"] = hashlib.sha256(data.SAMPLE_IDS.read_bytes()).hexdigest()
    result["losses"] = losses.tolist()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=1))
    print(f"wrote {out_path}: mean loss {result['mean_loss']:.4f} over {len(losses)} documents")


if __name__ == "__main__":
    main()
