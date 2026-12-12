# Pre-registration: quantization and compute-matched model size

**Status: FROZEN on December 12, 2026.** See section 11 for the freeze record. No evaluation on dataset D was run before this file was frozen.

The checks that informed this protocol (dataset inspection, duplicate removal, checkpoint availability, parameter counts, quantization settings and runtime) are recorded with their outputs in `experiments/prelim_data_inspection.ipynb`. That notebook computes no loss on dataset D.

Author: Nosa Omoregie (no239@njit.edu).  
Course: DS 677, Fall 2026.   
Repo: `NJIT-DS677-Deep-Learning/quant_scal_law`.

---

## 1. Claim

> It is claimed that 4-bit post-training quantization moves the loss-minimizing model size among compute-matched Pythia checkpoints (equal training compute, C ≈ 6ND) to a larger model than at 16-bit precision, and this claim will be tested against the 16-bit evaluation of the same checkpoints as baseline on BBC News articles from June 2025 (`RealTimeData/bbc_news_alltime`, subset `2025-06`).

Relationship to the claim approved at Milestone 2 (Nov 8, 2026): the substance is unchanged (the configuration that is best at full precision is not the best once quantized). The rewording adds a direction, a named baseline and a named dataset, and scopes the claim to what Pythia checkpoints can test. The memory-budget frontier from the original wording is kept as a secondary analysis (section 8).

## 2. Definitions

- **N**: non-embedding parameter count (all parameters minus the input and output embedding matrices). Values for all five models were computed from the loaded weights on Dec 12, 2026; the 70m, 160m and 410m values match the Pythia model card.
- **D**: training tokens seen = checkpoint step × 2,097,152.
- **C**: training compute ≈ 6 · N · D FLOPs.
- **Loss**: mean next-token cross-entropy in nats per token.
- **16-bit**: weights loaded as `torch.float16`, no quantization.
- **8-bit**: bitsandbytes `load_in_8bit=True`.
- **4-bit**: bitsandbytes `load_in_4bit=True`, `bnb_4bit_quant_type="nf4"`, `bnb_4bit_use_double_quant=False`, `bnb_4bit_compute_dtype=torch.float16`.

## 3. Models and checkpoints

Models: `EleutherAI/pythia-70m`, `-160m`, `-410m`, `-1b`, `-2.8b` (standard, non-deduplicated).

**Matching rule.** For budget C0/f, the target step for a model is 143,000 × N(70m) / N(model) / f. The checkpoint used is the available checkpoint with the smallest absolute difference from the target step. Available checkpoints are steps 0, 1, 2, 4, …, 512, and every 1,000 from 1,000 to 143,000.

**Primary budget C0** = the full 70M run ≈ 3.40 × 10¹⁹ FLOPs.

| Model | N (non-embedding) | Target step | Checkpoint | Actual / target compute |
|---|---|---|---|---|
| 70m | 18,915,328 | 143,000 | step143000 | 1.00 |
| 160m | 85,056,000 | 31,801 | step32000 | 1.01 |
| 410m | 302,311,424 | 8,947 | step9000 | 1.01 |
| 1b | 805,736,448 | 3,357 | step3000 | 0.89 |
| 2.8b | 2,517,652,480 | 1,074 | step1000 | 0.93 |

The rule governs. All listed checkpoint branches were confirmed to exist on Dec 12, 2026. `src/matching.py` reproduces these tables from the rule.

## 4. Dataset D and sampling

**Source.** Hugging Face dataset `RealTimeData/bbc_news_alltime`, subset `2025-06`, field `content`. The subset is read directly from its parquet file (`2025-06/train-00000-of-00001.parquet`) with pandas, on both platforms. The Pile paper (arXiv 2101.00027) is dated December 31, 2020, so these articles were published about four and a half years after the training data was assembled.

**Construction of the sample, in this order.**

1. Drop rows whose `content` is empty (2,671 rows become 2,668).
2. Tokenize `content` with the Pythia tokenizer, adding no special tokens (the tokenizer adds none by default). Keep articles with at least 512 tokens (1,747 articles).
3. An article's **evaluated text** is its first 512 tokens.
4. Remove duplicates: where two or more articles have identical evaluated text, keep the first in the row order of the parquet file (1,204 articles remain).
5. Draw 1,000 of these without replacement using pandas `sample(n=1000, random_state=677)`.

The sample is drawn once. The row indices and `link` values of the 1,000 sampled articles are saved to the repo as `experiments/sample_ids.csv`, and every run reads that file, so the sample cannot differ between platforms or library versions. Article text is not committed.

**Measurement.** A document's loss is the mean cross-entropy over its 511 predicted tokens. At every precision the model's output logits are converted to 32-bit floating point before the cross-entropy is computed, so that the loss arithmetic itself is the same in all conditions. The same 1,000 documents are used for every model, checkpoint and precision.

**Basis for the duplicate rule.** The counts above were obtained on Dec 12, 2026 from the text alone, before any loss on D was computed. The dataset repeats articles that were crawled on more than one day: 917 of 2,668 rows are exact copies of another row. After step 4, TF-IDF cosine similarity between evaluated texts has a maximum of 0.81, and the most similar remaining pairs are different articles about the same story, so no similarity threshold is applied in the primary analysis.

## 5. Primary analysis and verdict rule

All steps use the primary budget C0 unless section 6 applies.

1. **A** = the model with the lowest mean 16-bit loss over the 1,000 documents.
2. **B** = the next larger model in the list of section 3.
3. For each document i: dᵢ = (4-bit loss of A) − (4-bit loss of B).
4. Compute the mean of d and its two-sided 95% confidence interval using the paired t interval (n − 1 degrees of freedom).

| 95% interval for mean d | Verdict |
|---|---|
| Entirely above 0 | **Claim holds** |
| Entirely below 0 | **Claim fails** |
| Contains 0 | **Claim not supported** |

Nothing else affects the verdict.

## 6. Fallback order

If A is `pythia-2.8b` (no larger model exists), repeat section 5 at budget C0/4. If A is again `pythia-2.8b`, repeat at C0/16. If A is `pythia-2.8b` at all three budgets, the verdict is **untestable with these models**.

| Model | C0/4 checkpoint | Actual / target | C0/16 checkpoint | Actual / target |
|---|---|---|---|---|
| 70m | step36000 | 1.01 | step9000 | 1.01 |
| 160m | step8000 | 1.01 | step2000 | 1.01 |
| 410m | step2000 | 0.89 | step512 | 0.92 |
| 1b | step1000 | 1.19 | step256 | 1.22 |
| 2.8b | step256 | 0.95 | step64 | 0.95 |

## 7. Technical failures

- Results from Colab and Wulver are both valid, since both run the same tagged code. If a configuration is run on both, the Wulver result is used and the difference is reported.
- If A or B cannot be evaluated at 4-bit on either platform, the verdict at that budget is **untestable**. No other model is substituted.
- Any other failure is recorded in section 12.

## 8. Secondary analyses (descriptive, cannot change the verdict)

Each of these is labeled "exploratory" in the report.

- 8-bit results for the same checkpoints.
- The comparison of section 5 at budgets C0/4 and C0/16 when they are not used as fallbacks.
- Quantization penalty (4-bit loss − 16-bit loss) plotted against log N along each compute-matched line.
- Fitted optimum (parabola in log N) at each precision.
- Peak inference memory per configuration, and the best configuration under 2 GB and 4 GB budgets.
- Run-to-run variance using PolyPythias seeds for sizes up to 410M.
- Robustness to same-story clustering: the comparison of section 5 repeated after removing, in sample order, every article whose TF-IDF cosine similarity to an earlier retained article is 0.5 or higher (scikit-learn `TfidfVectorizer(stop_words="english", min_df=2)` fitted on the evaluated texts of the 1,204 unique articles). On Dec 12, 327 of the 1,204 had a neighbor at or above 0.5.

The replication anchor (report section C) is separate from this protocol and uses a different dataset.

## 9. Controls against peeking

- All development and smoke tests use scratch text that is not part of D.
- Timing tests use scratch text.
- The first run on D uses code at a git tag created after the freeze commit.
- No loss on D for any model is viewed before the freeze commit.

## 10. Limitations known in advance

- One training run per configuration: the interval reflects evaluation sampling only.
- Checkpoints from the middle of a longer run are not models trained to that budget (the learning-rate schedule has not finished). The 1B and 2.8B checkpoints at C0 are very early in training.
- Checkpoint rounding leaves up to 11% compute mismatch at C0 and up to 22% at C0/16.
- A is selected on the same documents used for the test. This biases the test against the claim.
- The rule does not test whether a model smaller than A wins at 4-bit. The full table is reported.
- Quantization here is weight quantization through bitsandbytes, one method among several.
- The interval treats articles as independent. Exact duplicates are removed, but different articles about the same story remain (see the robustness analysis in section 8).
- The text is used as scraped. About 7% of the unique long articles (90 of 1,204) open with a video-player notice of roughly 20 tokens.
- Requiring 512 tokens excludes short items, so the result describes longer news articles.
- The dataset card states no license. The text is used for evaluation only and is not redistributed.

## 11. Freeze record

- **Frozen version.** The frozen version of this file is the commit carrying the git tag `prereg-frozen`. A file cannot contain the hash of its own commit, so the hash is recorded outside this file: in the GitHub issue below, in the README and in the final report. The commit and tag timestamps are the authoritative freeze time.
- **Evaluation code.** Runs on dataset D use the code at the git tag `eval-v1`, created after `prereg-frozen`.
- **Instructor notice.** A GitHub issue titled "Pre-registered protocol and reworded claim" is opened in this repository immediately after the freeze, quoting the commit hash.
- **Library versions, pinned in `requirements.txt`.** transformers 5.27.1, bitsandbytes 0.51.0, accelerate 1.16.0.
- **PyTorch, not pinned.** 2.14.1+cu130 on Colab (Tesla T4); 2.15.0+cu132 on Wulver (A100 10 GB slice, Python 3.11.18).

After the freeze this file is changed only by additions to section 12.

## 12. Deviations from protocol

None yet. Any deviation after freezing is listed here with date, reason, and whether it could affect the verdict.
