# Quantization-Adjusted Scaling Law Pareto Frontiers: Investigating Inference-Optimal Scaling Laws for Neural Language Models

## Claim

> It is claimed that 4-bit post-training quantization moves the loss-minimizing model size among compute-matched Pythia checkpoints (equal training compute, C ≈ 6ND) to a larger model than at 16-bit precision, and this claim will be tested against the 16-bit evaluation of the same checkpoints as baseline on BBC News articles from June 2025 (`RealTimeData/bbc_news_alltime`, subset `2025-06`).

Author: Nosa Omoregie (no239@njit.edu)  
Course: DS 677 Deep Learning, Fall 2026, Research Track

> **Reading this README.** Passages marked **[TO BE REVISED]** describe parts of the project that are not finished. They state what is planned and will be replaced as the work is completed.

## Project status

**[TO BE REVISED]** as each stage is completed.

| Stage | Status |
|---|---|
| Preliminary data inspection and technical checks | Done: `experiments/prelim_data_inspection.ipynb` |
| Test protocol frozen | Done: `PREREGISTRATION.md`, git tag `prereg-frozen` |
| Evaluation code | Done: `src/`, smoke-tested on scratch text on Colab and Wulver |
| Checkpoint identity verification on LAMBADA | Done: `experiments/anchor/checkpoint_verification.csv` (entry 6 below) |
| Runs on Wulver | Done: all 45 configurations at commit `1c9ef2d` (entry 7 below), `experiments/results/wulver/`; the first sweep at `eval-v1` is superseded (entry 5) |
| Runs on Colab (primary budget, exploratory) | Done: 10 configurations at commit `1c9ef2d`, `experiments/results/colab/` |
| Verdict | Done: **Claim fails**, `experiments/results/wulver/verdict.json` (see Results) |
| Results summary and figures | Done: `report/assets/` (made by `scripts/results_summary.py` and `src/plots.py`) |
| Demo notebook | Done: `demo/demo.ipynb` |
| Report and video | In progress |

## How the claim is tested

The full protocol is in [`PREREGISTRATION.md`](PREREGISTRATION.md). It was fixed before any model was evaluated on the dataset. The frozen version is the commit tagged `prereg-frozen`.

Freeze commit hash: a7de0329228f7494feb8bb3b08fe1b55e80d3ad3

In brief:

1. **Compute-matched checkpoints.** Five Pythia models are compared at equal training compute, C ≈ 6ND, where N is the non-embedding parameter count and D is the number of training tokens seen. Larger models are taken from earlier in training.

   | Model | Non-embedding parameters | Checkpoint |
   |---|---|---|
   | pythia-70m | 18,915,328 | step143000 |
   | pythia-160m | 85,056,000 | step32000 |
   | pythia-410m | 302,311,424 | step9000 |
   | pythia-1b | 805,736,448 | step3000 |
   | pythia-2.8b | 2,517,652,480 | step1000 |

2. **Data.** 1,000 BBC News articles from June 2025, published about four and a half years after the Pythia training data was assembled. The first 512 tokens of each article are evaluated. Duplicate articles are removed before sampling.

3. **Baseline.** The same checkpoints evaluated at 16-bit precision. Model A is the one with the lowest mean 16-bit loss. Model B is the next larger model.

4. **Test.** For each article, d = (4-bit loss of A) − (4-bit loss of B). The verdict depends only on the 95% confidence interval for the mean of d.

   | 95% interval for mean d | Verdict |
   |---|---|
   | Entirely above 0 | Claim holds |
   | Entirely below 0 | Claim fails |
   | Contains 0 | Claim not supported |

Fallback budgets, secondary analyses and known limitations are listed in the protocol.

### Relationship to the Milestone 2 claim

The claim approved at Milestone 2 on November 8, 2026 is preserved in [`report/M2README.md`](report/M2README.md). The substance is unchanged: the configuration that is best at full precision is not the best once quantized. The present wording adds a direction, a named baseline and a named dataset, and limits the claim to what Pythia checkpoints can test.

## Clarifications after the freeze

The frozen protocol states that deviations are recorded in its section 12. To keep the frozen file identical to the tagged version, post-freeze notes are recorded here instead. Entries 1 to 4 were made before any evaluation on the dataset; entries 5 to 7 were made after the first evaluation at tag `eval-v1` and before any evaluation with the `eval-v2` code.

1. **December 12, 2026.** Batch size is fixed at 1 for every configuration. Smoke tests on scratch text showed that the loss depends slightly on batch size (pythia-70m at 4-bit: 0.4250 at batch 1, 0.4188 at batches of 4 to 32). A single batch size for all models removes this as a source of difference between models. This clarifies the measurement and does not change the verdict rule.

2. **December 12, 2026.** All configurations that enter one comparison (the five models of one compute budget, at both 16-bit and 4-bit) are taken from a single platform. Wulver is used. If Wulver cannot complete a budget's full set, the whole set for that budget is taken from Colab; single configurations are never mixed across platforms. Smoke tests on scratch text showed platform-dependent differences of up to 0.01 in the loss for pythia-70m. This clarifies section 7 of the protocol and does not change the verdict rule.

3. **December 12, 2026.** On Wulver, every evaluation run uses one GPU slice type (NVIDIA A100, MIG 2g.10gb). A job assigned another slice type exits without evaluating and is resubmitted. All results entering one comparison must carry the same GPU name. A diagnostic on original scratch prose (pythia-70m, four chunks of 512 tokens, batch 1) gave mean differences of -0.0028 (16-bit) and -0.0062 (4-bit) between Colab and a Wulver 2g slice, and +0.0072 (4-bit) between a Wulver 1g and 2g slice; repeated runs on the same slice type were identical. Four chunks cannot distinguish a systematic offset from zero-mean numerical noise, so the rule is adopted as a precaution. This tightens entry 2 and does not change the verdict rule.

4. **December 12, 2026.** A configuration that produces a non-finite loss for any document is treated as a technical failure under section 7 of the protocol. If that configuration is needed to select model A (any 16-bit result at the budget), or is A or B at 4-bit, the verdict at that budget is untestable. No other model or precision setting is substituted.

5. **December 12, 2026 (after evaluation at `eval-v1`).** Defect: the nine `pythia-2.8b` results at tag `eval-v1` were computed on the final model's weights, not on the checkpoints the protocol names (steps 1000, 256 and 64). Evidence: the 1,000 per-document losses of `pythia-2.8b` were bit-identical at the three steps, at 16-bit, 8-bit and 4-bit alike, and no other model showed this. Cause: in the Hub repository `EleutherAI/pythia-2.8b`, each of these step branches holds that step's weights as two split files (`model-00001-of-00002.safetensors`, `model-00002-of-00002.safetensors`, different at every step) and also a single file `model.safetensors` that is identical to the one on `main` (sha256 `ab496f1c3fd79e3c…`, 5,684,693,096 bytes); `from_pretrained` loads the single file when present. The file on `main` is the final model (step 143000): its parameter tensors have the same names, shapes and sampled bytes as the step-143000 file, plus three legacy buffers per layer. All nine `pythia-2.8b` results at `eval-v1` are therefore invalid, and the first analysis output ("Untestable with these models", kept in `experiments/results/wulver/superseded/`) rests on them and is superseded. Every other evaluated checkpoint has only its own `model.safetensors`, different from `main`. At the time of the fix, the 16-bit mean losses of all configurations had been seen (they are printed by the analysis); no 4-bit comparison had been computed or viewed (the only 4-bit and 8-bit operation was an equality check of the `pythia-2.8b` per-document losses across its own three steps). The fix loads the weights that belong to the requested step, refuses to evaluate a non-final step whose weights are identical to those on `main`, and records the weight file names and hashes in every results file. It changes no rule, threshold, sample or model; the 45 configurations are re-run at a new tag, `eval-v2`. The `pythia-2.8b` lines in the inspection notebook and in the smoke tests also used the final weights; this affects only their loss values, not the parameter counts, memory or timing reported there.

6. **December 12, 2026 (after evaluation at `eval-v1`, before any evaluation at `eval-v2`).** A checkpoint verification outside the protocol was run before `eval-v2`, on LAMBADA (`lambada_openai`, zero-shot, float16, LM Evaluation Harness 0.4.13), with no use of the BBC data. Branch audit (`scripts/audit_branches.py`, `experiments/branch_audit.json`): in all five repositories (155 branches each), the weight files chosen for every evaluated checkpoint appear in no other branch; 76 of the 154 `pythia-2.8b` step branches (step0 to step140000) hold a file identical to the final model's `model.safetensors`, and none of the other four models has such a branch. Exact match (accuracy within 0.01 and log perplexity within 0.05 of the value published in `EleutherAI/pythia` at commit `a19eecb`): all eight checkpoints with a published value for their step matched (pythia-70m 143000; pythia-410m 512; pythia-1b 3000, 1000, 256; pythia-2.8b 1000, 256, 64), with differences of at most 0.0002 in accuracy and 0.0063 in log perplexity. Bracketing (reproduced value within the range of the published values at the nearest published steps below and above, widened by the same tolerances): three of seven checks passed (pythia-160m 2000, pythia-410m 2000 and 9000) and four failed: pythia-70m 36000 (accuracy 0.1813 and log perplexity 5.0418, against 0.2234 and 4.7715 at step 33000 and 0.2282 and 4.7217 at step 43000; misses of 0.0321 and 0.2203), pythia-160m 32000 (0.3549 and 3.4407, against 0.3394 and 3.5907 at step 23000 and 0.3315 and 3.6129 at step 33000; misses of 0.0055 and 0.1000), pythia-160m 8000 (accuracy 0.3252, against 0.2276 at step 3000 and 0.2998 at step 13000; miss of 0.0154; log perplexity inside its range) and pythia-70m 9000 (accuracy 0.2216, against 0.1213 at step 3000 and 0.2104 at step 13000; miss of 0.0012; log perplexity inside its range). The bracketing criterion assumed smooth change between published steps; the published curves for pythia-70m and pythia-160m are not monotonic at that spacing (pythia-70m accuracy 0.228, 0.253 and 0.233 at steps 43000, 53000 and 63000, with log perplexity 4.72, 4.55 and 4.62; pythia-160m accuracy 0.345 to 0.399 and log perplexity 3.50 to 3.21 from step 53000 to step 63000). Neighbour check: all eight published neighbour steps of the four failed checkpoints (pythia-70m 3000, 13000, 33000, 43000; pythia-160m 3000, 13000, 23000, 33000) reproduced their published values exactly (differences of at most 0.0006 in accuracy and 0.0005 in log perplexity). Local variation (descriptive), differences of each failed checkpoint from the steps 1,000 away: pythia-70m 36000 against 35000 and 37000, accuracy -0.0487 and -0.0714, log perplexity +0.3646 and +0.4850; pythia-160m 32000 against 31000 and 33000, accuracy -0.0062 and +0.0237, log perplexity +0.0245 and -0.1721; pythia-160m 8000 against 7000 and 9000, accuracy +0.0629 and +0.0398, log perplexity -0.3486 and -0.1632; none requested for pythia-70m 9000. These differences over 1,000 steps are as large as or larger than the bracketing misses. The four failures are recorded as failures in `experiments/anchor/checkpoint_verification.csv` and are a stated limitation. The author decided to proceed because the weights are unique within their repositories, are byte-identical to those loaded at `eval-v1`, and every checkable step of those repositories reproduces its published value.

7. **December 12, 2026 (before any evaluation with the `eval-v2` code).** The evaluation after the checkpoint fix is run at commit `1c9ef2d`, a descendant of the tag `eval-v2` (`e4fcbec`), and not at the tag itself. The tag's tree still contains the 45 superseded `eval-v1` results at the paths where new results are written, and the evaluation script does not overwrite existing files. Commit `1c9ef2d` differs from `eval-v2` only in moving those files to `experiments/results/wulver/superseded/` and extending the note there. The evaluation code is identical: `git diff eval-v2 1c9ef2d` shows no change to `src/evaluate.py`, `src/weights.py`, `src/data.py`, `src/matching.py` or the Wulver job and submission scripts. Every results file records commit `1c9ef2d`.

## Links

**[TO BE REVISED]**

- Final report (PDF): *to be added*
- Video presentation: https://drive.google.com/file/d/1TlBGR9gsDYIccnID8-crhrJUhtttDbbW/view?usp=sharing
- Demo notebook: [`demo/demo.ipynb`](demo/demo.ipynb) (runs the method on scratch text and shows the project results)
- Results summary: [`report/assets/results_summary.md`](report/assets/results_summary.md)

## Repository layout

```
README.md                  claim, links, how to run
PREREGISTRATION.md         frozen test protocol
requirements.txt           Python dependencies
requirements-anchor.txt    extra libraries for the replication anchor (Colab only)
src/                       code: evaluation, weight selection, sampling, checkpoint matching,
                           analysis, figures, replication anchor
tests/                     unit tests for the code in src/ and scripts/
scripts/                   sweep configuration runner; Wulver setup, submission, resubmission
                           and fetch; checkpoint and branch audits
experiments/               records: notebooks, sample list, audits
├── results/wulver/        results files from Wulver (superseded/ holds the eval-v1 set)
├── results/colab/         results files from Colab
├── anchor/                LAMBADA replication anchor and checkpoint verification
└── wulver/                Wulver environment files, job script and logs
demo/                      self-contained demo notebook
report/                    report drafts, final PDF, Milestone 2 README
```

The unit tests are run with `pytest` from the repository root.

## How to run

### 1. Requirements

- Python 3.11 or later.
- A CUDA GPU for the 8-bit and 4-bit runs. Quantization through bitsandbytes does not run on a CPU.
- A free Hugging Face account and a read token. Each user supplies their own token.

Three libraries are pinned so that every platform runs the same model and quantization code: `transformers==5.27.1`, `bitsandbytes==0.51.0`, `accelerate==1.16.0`. PyTorch is not pinned, and each platform keeps its own build.

### 2. Local setup

```bash
git clone https://github.com/NJIT-DS677-Deep-Learning/quant_scal_law.git
cd quant_scal_law
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
hf auth login          # paste a Hugging Face read token when asked
```

`requirements.txt` installs the GPU build of PyTorch. On a machine without a GPU it still installs and is sufficient for the sampling and analysis code, but the download is large. The `torch` line can be commented out if only those parts are needed.

### 3. Google Colab

Colab runs go through [`experiments/colab_launcher.ipynb`](experiments/colab_launcher.ipynb), which clones this repository at a chosen git reference, installs `requirements.txt` and calls `scripts/run_configs.py`. No experiment logic is written in the notebook.

1. Open the launcher in Colab and select a GPU runtime (Runtime > Change runtime type).
2. Set `REF`, `GROUP` and `SMOKE` in the first code cell, then run all cells.
   - Smoke test on scratch text: `REF = "main"`, `GROUP = "smoke"`, `SMOKE = True`.
   - Evaluation runs: `REF = "eval-v2"`, `GROUP` one of `c0`, `c0-int8`, `c0-4`, `c0-16` or `all`, `SMOKE = False`. The groups are listed in priority order in `scripts/run_configs.py`.
3. The results files, written to `experiments/results/colab/`, are downloaded as a zip archive at the end, to be committed from a local clone.

The models and the dataset are public, so no Hugging Face token is required. A token stored as the Colab secret `HF_TOKEN`, with notebook access turned on, raises the download rate limit.

Notes on Colab:

- Evaluation runs use a fresh runtime (Runtime > Disconnect and delete runtime, then connect again) in which only `requirements.txt` has been installed. The replication anchor installs the LM Evaluation Harness (`requirements-anchor.txt`), which changes other libraries (it downgrades `huggingface_hub`, which then has to be restored to 2.7.0); a runtime used for the anchor is not reused for evaluation runs.
- A free Colab account has one GPU runtime at a time. Another open runtime has to be disconnected first.
- When Colab is driven through the Colab MCP server (as Claude Code does), the server opens its notebook in the system's default browser, so the default browser must be the one signed in to Colab. If the wrong browser opens, change the default browser and reconnect the server with `/mcp`.
- Results are kept only while the runtime lives. The launcher downloads them as a zip archive at the end, to the browser's download folder.
- Colab results are written to `experiments/results/colab/` and are never mixed with Wulver results in one comparison (README, "Clarifications after the freeze", entry 2).

One configuration can also be run directly from a clone:

```python
!python src/evaluate.py --model pythia-70m --step 143000 --precision int4 --smoke
```

`src/evaluate.py` refuses to evaluate on the dataset (without `--smoke`) unless the git tag `eval-v2` exists, the checked-out commit is that tag or a descendant of it, and no tracked file is modified.

### 4. Wulver (NJIT HPC)

These steps assume a DS 677 course account. Replace `<COURSE_DIR>` with the personal course directory and `<ACCOUNT>` with the course account string, both from the NJIT HPC access email. The scripts in this repository contain the author's directory and account, and must be edited for another account.

1. Build the `ds677` conda environment in the course directory by following the course Wulver guidelines (environment created with `-p`, built through a batch job, activation hook installed). The files used for this project are kept as a record in `experiments/wulver/` (`ds677.yml`, `install_ds677.sh`, `verify_ds677.sh` and their logs). If the environment lacks any library in `requirements.txt`, install it with `pip install -r requirements.txt` after activating the environment; `pytest` is needed only for the unit tests.
2. Log in to Hugging Face once on a login node. The home directory has a small quota, so the token and the model cache are kept in the course directory. Activate the environment first (the `hf` command is installed in it), then set `HF_HOME` before logging in, so that the token is saved under that folder:

```bash
module load Miniforge3
conda activate <COURSE_DIR>/envs/ds677
export HF_HOME=<COURSE_DIR>/hf_cache
hf auth login          # paste a Hugging Face read token when asked
hf auth whoami         # checks the login
```

   Every job script sets the same `HF_HOME` (`export HF_HOME=<COURSE_DIR>/hf_cache` in `experiments/wulver/eval.sbatch`), so jobs find the token and reuse the downloaded models.

3. One-time setup, run from a local clone: clones this repository into the course directory, creates the cache folder and checks the pinned library versions.

```bash
ssh wulver 'bash -s' < scripts/wulver_setup.sh
```

4. Submit jobs from a local clone. The script brings the clone on Wulver to the given git reference and submits one job per configuration with `experiments/wulver/eval.sbatch`. Configurations whose results file already exists are skipped.

```bash
scripts/wulver_submit.sh main smoke --smoke    # smoke test on scratch text
scripts/wulver_submit.sh eval-v2 c0            # evaluation runs, primary budget
```

5. Jobs that exit because they were given a GPU slice other than MIG 2g.10gb (exit code 3) are resubmitted, at most five times per configuration:

```bash
scripts/wulver_resubmit.sh
```

6. Copy results (`experiments/results/wulver/`) and job logs back into the local clone. Existing local results files are never overwritten:

```bash
scripts/wulver_fetch.sh
```

Every job names the partition, account, quality of service and a time limit:

```bash
#SBATCH --partition=course_gpu
#SBATCH --account=<ACCOUNT>
#SBATCH --qos=course
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --time=00:45:00
```

The GPU is a 10 GB slice of an A100, and one GPU can be requested per job. Job logs are kept in `experiments/wulver/logs/`.

Optional: the scripts above open several SSH connections. With connection sharing, the NJIT login (password and Duo) is needed once, and later connections reuse it. Add to `~/.ssh/config` on the local machine:

```
Host wulver
    HostName wulver.njit.edu
    User <UCID>
    ControlMaster auto
    ControlPath ~/.ssh/cm-%r@%h-%p
    ControlPersist 8h
```

`ssh wulver` then opens the shared connection; `ssh -O exit wulver` closes it.

Environment verified on December 12, 2026: Python 3.11.18, PyTorch 2.15.0 (CUDA 13.2), transformers 5.27.1, bitsandbytes 0.51.0, accelerate 1.16.0.

### Analysis

Each platform's results are kept in their own folder, and one comparison uses one platform. The verdict is computed from one folder, named explicitly:

```bash
python src/analysis.py --results experiments/results/wulver
```

The verdict is also saved as `verdict.json` in that folder. Results files that are non-finite or inconsistent (different sample, platform, GPU name or git commit, a batch size other than 1, a smoke run, fewer than 1,000 documents, or no record of the weight files loaded) are refused.

Figures are made from one folder in the same way. They are descriptive and do not change the verdict:

```bash
python src/plots.py --results experiments/results/wulver --out report/figures
```

### Which weights are loaded

Each Pythia checkpoint is a branch (`step<N>`) of the model's Hugging Face repository. In `EleutherAI/pythia-2.8b`, many step branches hold the step's own weights as two split files and also a copy of the final model's single file `model.safetensors`; loading by branch name alone then loads the final model (README, "Clarifications after the freeze", entry 5). `src/weights.py` therefore chooses the files from the Hub metadata: the single file when it is the only weight file, the split files when the single file is identical to the one on `main`, and a refusal in any other case. A non-final step whose chosen files equal the final model's is refused, and every results file records the names and SHA-256 hashes of the files loaded. `scripts/audit_checkpoints.py` and `scripts/audit_branches.py` check the choice for all evaluated checkpoints.

### Demo

[`demo/demo.ipynb`](demo/demo.ipynb) runs the method on `pythia-70m` at 16-bit, 8-bit and 4-bit on original scratch prose, in a few minutes on one GPU. Open it in Colab with a GPU runtime and run all cells; it clones the repository and installs `requirements.txt` itself.

### 5. Reproducing the preliminary inspection

`experiments/prelim_data_inspection.ipynb` can be run now. Open it in Colab with a GPU runtime and the `HF_TOKEN` secret, then choose Runtime > Restart session and run all. It inspects the dataset and checks the models on scratch text. It computes no loss on the evaluation dataset. A PDF of the executed notebook is in `report/prelim_data_inspection.pdf`.

## Data

The evaluation text comes from the Hugging Face dataset `RealTimeData/bbc_news_alltime` [4]. The dataset card states no license, and the articles are BBC copyright. The text is used for evaluation only. No article text is stored in this repository; the sample is recorded as row indices and links.

## Results

**Verdict: Claim fails.** At the primary budget C0, `pythia-410m` (step 9000) has the lowest mean 16-bit loss and is model A; model B is `pythia-1b` (step 3000). At 4-bit, the mean of d = (loss of A) − (loss of B) over the 1,000 articles is −0.1969 nats per token, with a 95% paired t interval of [−0.2001, −0.1937]. The interval lies entirely below 0. A has the lower 4-bit loss on all 1,000 articles. 4-bit quantization did not move the best compute-matched model to a larger one. Source: `experiments/results/wulver/verdict.json` (Wulver, A100 MIG 2g.10gb, commit `1c9ef2d`).

Mean loss in nats per token at the primary budget C0 (Wulver):

| Model | Step | 16-bit | 8-bit | 4-bit | 4-bit penalty |
|---|---|---|---|---|---|
| pythia-70m | 143000 | 3.7091 | 3.7173 | 3.9128 | +0.2037 |
| pythia-160m | 32000 | 3.2401 | 3.2424 | 3.2942 | +0.0542 |
| pythia-410m (A) | 9000 | 3.1525 | 3.1533 | 3.1811 | +0.0287 |
| pythia-1b (B) | 3000 | 3.3685 | 3.3690 | 3.3780 | +0.0095 |
| pythia-2.8b | 1000 | 4.4596 | 4.4597 | 4.4664 | +0.0068 |

The 4-bit penalty shrinks as model size grows, as the claim assumes. At this budget it is about ten times too small to close the 16-bit gap between A and B (0.216).

Exploratory results, which cannot change the verdict (all in [`report/assets/results_summary.md`](report/assets/results_summary.md)):

- The same comparison at 8-bit, and at budgets C0/4 and C0/16 at 4-bit and 8-bit, also has its interval entirely below 0.
- After removing same-story articles (TF-IDF cosine similarity of 0.5 or more to an earlier article, protocol section 8), 872 articles remain; mean d −0.1972, 95% interval [−0.2006, −0.1939].
- Colab (Tesla T4) repeats the C0 comparison with the same A, B and verdict; mean d −0.1969, 95% interval [−0.2001, −0.1937].
- The fitted optimum and the PolyPythias seed analysis of protocol section 8 were not performed.

![Mean loss against model size](report/assets/loss_vs_size.png)

![Quantization penalty against model size](report/assets/penalty_vs_logN.png)

![Mean loss against peak inference memory](report/assets/memory_vs_loss.png)

The values plotted are listed in [`report/assets/plotted_values.csv`](report/assets/plotted_values.csv).

## References

[1] J. Hoffmann et al., "Training compute-optimal large language models," in *Proc. 36th Conf. Neural Inf. Process. Syst.*, New Orleans, LA, USA, Nov. 28–Dec. 9, 2022, pp. 30016–30030.

[2] T. Kumar et al., "Scaling laws for precision," 2024, *arXiv:2411.04330v2*.

[3] S. Biderman, H. Schoelkopf, Q. Anthony, H. Bradley, K. O'Brien, E. Hallahan, M. A. Khan, S. Purohit, U. S. S. Prashanth, E. Raff, A. Skowron, L. Sutawika, and O. van der Wal, "Pythia: A suite for analyzing large language models across training and scaling," 2023, *arXiv:2304.01373*. 

[4] Y. Li, F. Guerin, and C. Lin, "LatestEval: Addressing data contamination in language model evaluation through dynamic and time-sensitive test construction," in *Proc. AAAI Conf. Artif. Intell.*, vol. 38, no. 17, 2024, pp. 18600–18607.

[5] L. Gao, S. Biderman, S. Black, L. Golding, T. Hoppe, C. Foster, J. Phang, H. He, A. Thite, N. Nabeshima, S. Presser, and C. Leahy, "The Pile: An 800GB dataset of diverse text for language modeling," 2020, *arXiv:2101.00027*. 

