# Quantization-Adjusted Scaling Law Pareto Frontiers: Does 4-Bit Quantization Move the Compute-Optimal Model Size?

**Nosa Omoregie** *(no239@njit.edu)*  
**DS 677 Deep Learning**  
**Fall 2026**  
**Final Report: Research Track**  
**December 13, 2026**

- **Repository:** https://github.com/NJIT-DS677-Deep-Learning/quant_scal_law
- **Video presentation:** https://drive.google.com/file/d/1TlBGR9gsDYIccnID8-crhrJUhtttDbbW/view?usp=sharing

> **Claim.** It is claimed that 4-bit post-training quantization moves the loss-minimizing model size among compute-matched Pythia checkpoints (equal training compute, C ≈ 6ND) to a larger model than at 16-bit precision, and this claim will be tested against the 16-bit evaluation of the same checkpoints as baseline on BBC News articles from June 2025 (`RealTimeData/bbc_news_alltime`, subset `2025-06`).

> **Verdict.** The claim fails. At the primary compute budget the best model at 16-bit (`pythia-410m`) remains better than the next larger model (`pythia-1b`) at 4-bit on every one of 1,000 articles. The mean loss difference is −0.197 nats per token (95% interval −0.200 to −0.194).

**How to read this report.** The test protocol was fixed and tagged in git before any model was evaluated on the dataset (`PREREGISTRATION.md`, tag `prereg-frozen`). Everything labeled *exploratory* was not part of the verdict rule. Departures from the plan, including one invalid first run, are reported in sections D and E and in the README section "Clarifications after the freeze".

---

## A. Model and Claim

### A.1 The model

The model family is Pythia [1], a suite of decoder-only transformer language models released by EleutherAI. The architecture is GPT-NeoX: token embeddings feed a stack of identical blocks, each containing multi-head causal self-attention and a feed-forward network, followed by a final layer normalization and an unembedding layer that produces a distribution over the next token. Three design choices distinguish it from the original GPT-2 layout: rotary position embeddings, which encode position by rotating query and key vectors instead of adding a learned position vector; attention and feed-forward sublayers computed in parallel from the same block input; and untied input and output embedding matrices. All models share one byte-pair-encoding tokenizer and a context length of 2,048 tokens.

Five sizes are used here.

| Model | Layers | Hidden size | Heads | Non-embedding parameters |
|---|---|---|---|---|
| pythia-70m | 6 | 512 | 8 | 18,915,328 |
| pythia-160m | 12 | 768 | 12 | 85,056,000 |
| pythia-410m | 24 | 1,024 | 16 | 302,311,424 |
| pythia-1b | 16 | 2,048 | 8 | 805,736,448 |
| pythia-2.8b | 32 | 2,560 | 32 | 2,517,652,480 |

Layer counts, hidden sizes and head counts are read from each model's configuration file.

### A.2 What Pythia contributes

The contribution of Pythia is experimental control, not a new architecture. Every model was trained on the same data (the Pile [2]) in the same order, for 143,000 steps of 2,097,152 tokens each, and 154 checkpoints per model were published: step 0, powers of two up to 512, and every 1,000 steps thereafter. Because data order is shared, a checkpoint's step number determines exactly how many tokens the model has seen. That property makes it possible to assemble sets of checkpoints with approximately equal training compute without training anything.

### A.3 Related work

Hoffmann et al. [3] showed that for a fixed training compute budget C ≈ 6ND (N parameters, D training tokens), loss is minimized by scaling N and D in roughly equal proportion, and that many earlier large models were too large for the data they saw. Their analysis locates the optimum along lines of constant compute. Kumar et al. [4] extended scaling laws to numerical precision and reported that the loss penalty from post-training quantization grows as a model is trained on more data. Read together, the two results suggest a question: along a line of constant compute, smaller models have seen more tokens per parameter and so should lose more when quantized, which could shift the best size toward a larger model at low precision.

Quantization here is weight quantization through the bitsandbytes library: 8-bit integer weights following Dettmers et al. [5] and 4-bit NormalFloat (NF4) weights following Dettmers et al. [6]. No retraining or calibration is involved.

### A.4 The claim and its history

The claim is stated at the top of this report. The version approved at Milestone 2 on November 8, 2026 read: "The compute-optimal allocation of model parameters and pretraining tokens as determined by Hoffmann et al. changes when the resulting models are deployed under constrained inference memory budgets with low-precision quantization." The substance is unchanged. The final wording adds a direction, a named baseline and a named dataset, and limits the claim to what Pythia checkpoints can test. The original wording also referred to inference memory budgets. The protocol tests the ranking of compute-matched models at fixed precision; the memory question is kept as a secondary, exploratory analysis (section D.5). The rewording was made before any evaluation and was reported to the instructor in a GitHub issue. The original README is preserved as `report/M2README.md`.

### A.5 The verdict rule, fixed in advance

1. At the primary budget C0 (the full training run of `pythia-70m`, about 3.4 × 10^19^ FLOPs), one checkpoint per model is chosen so that N × D is as close as possible to C0.
2. Model A is the one with the lowest mean 16-bit loss. Model B is the next larger model.
3. For each article, d = (4-bit loss of A) − (4-bit loss of B).
4. The claim holds if the 95% paired t interval for the mean of d lies entirely above zero, fails if entirely below, and is not supported if it contains zero.
5. If A is the largest model, the test is repeated at C0/4 and then C0/16.

| Model | Checkpoint at C0 | Actual / target compute |
|---|---|---|
| pythia-70m | step 143,000 | 1.00 |
| pythia-160m | step 32,000 | 1.01 |
| pythia-410m | step 9,000 | 1.01 |
| pythia-1b | step 3,000 | 0.89 |
| pythia-2.8b | step 1,000 | 0.93 |

N is the non-embedding parameter count, since embedding lookups contribute almost nothing to training compute.

![**Figure 1.** Design. Non-embedding parameters N against training tokens seen D, on log axes. Each line holds training compute C = 6ND fixed at one budget (C0, C0/4, C0/16); each point is the checkpoint used for one model, labeled at C0.](assets/design.png)

---

## B. Baseline

### B.1 What the baseline is

The baseline is the 16-bit (float16) evaluation of the same compute-matched checkpoints on the same articles. It is the simplest sensible alternative: the models as released, with no quantization. It also expresses the null hypothesis that quantization degrades all configurations about equally and leaves their ranking unchanged.

### B.2 The data

The evaluation text is BBC News from June 2025 [7], published about four and a half years after the Pile was assembled, so none of it can have been seen in training. The data were inspected before the protocol was frozen (`experiments/prelim_data_inspection.ipynb`), using the text alone and computing no model loss.

| Step | Articles |
|---|---|
| Rows in the June 2025 file | 2,671 |
| With non-empty text | 2,668 |
| With at least 512 tokens | 1,747 |
| After removing duplicated evaluated text | 1,204 |
| Sampled (seed 677) | 1,000 |

The inspection changed the design. The dataset was built by crawling the BBC site repeatedly, and 917 of the 2,668 rows are exact copies of another row. Sampling without removing them would have counted the same observation more than once and made the confidence interval too narrow. After removal, the highest TF-IDF cosine similarity between two evaluated texts is 0.81, and the most similar remaining pairs are different articles about the same story. The median article has 720 tokens; the first 512 tokens of each sampled article are evaluated. About 7% of the unique long articles open with a video-player notice of roughly 20 tokens, which was left in place and is a stated limitation.

### B.3 Giving the baseline a fair chance

Every configuration is measured identically: the same 1,000 articles, one article per forward pass, loss computed in 32-bit arithmetic from the model's output, the same code version, and on Wulver the same GPU type. A document's loss is the mean cross-entropy over its 511 predicted tokens, in nats per token.

### B.4 How the baseline performs

At the primary budget:

| Model (checkpoint) | Mean 16-bit loss | Perplexity |
|---|---|---|
| pythia-70m (step 143,000) | 3.709 | 40.82 |
| pythia-160m (step 32,000) | 3.240 | 25.54 |
| **pythia-410m (step 9,000)** | **3.152** | **23.39** |
| pythia-1b (step 3,000) | 3.369 | 29.04 |
| pythia-2.8b (step 1,000) | 4.460 | 86.46 |

The best model at 16-bit is `pythia-410m`, in the interior of the size range. This agrees in outline with Hoffmann et al., whose fitted frontier places the optimum for a budget of this size between 400 million and 1 billion parameters. The largest model, taken from step 1,000 of its training, is the worst: it has barely begun to learn.

At the smaller budgets the best model at 16-bit is smaller: `pythia-160m` at C0/4 (loss 3.402) and `pythia-70m` at C0/16 (loss 3.765). The best size falling with the budget is the pattern Hoffmann et al. describe. All 45 mean losses are in the appendix.

---

## C. Replication Anchor

### C.1 What was reproduced

The Pythia repository publishes benchmark results by model and training step. The number reproduced is zero-shot LAMBADA (OpenAI version): the accuracy with which the model predicts the final word of a passage, and the corresponding perplexity, over 5,153 passages. The final checkpoint (step 143,000) of each of the five models was evaluated at 16-bit using the LM Evaluation Harness, the same tool the Pythia authors used.

| Model | Accuracy, published | Accuracy, reproduced | Difference | Perplexity, published | Perplexity, reproduced | Difference |
|---|---|---|---|---|---|---|
| pythia-70m | 0.1846 | 0.1846 | 0.0000 | 142.43 | 141.53 | −0.90 |
| pythia-160m | 0.3284 | 0.3289 | +0.0006 | 38.06 | 38.00 | −0.07 |
| pythia-410m | 0.5162 | 0.5150 | −0.0012 | 10.83 | 10.84 | +0.01 |
| pythia-1b | 0.5620 | 0.5622 | +0.0002 | 7.92 | 7.92 | 0.00 |
| pythia-2.8b | 0.6472 | 0.6464 | −0.0008 | 5.04 | 5.04 | 0.00 |

### C.2 Discrepancies

Every accuracy is within 0.12 percentage points of the published value, and each difference is smaller than the published standard error. The one visible gap is the perplexity of `pythia-70m`, about 0.6% below the published value and still inside its published uncertainty. The Pythia README warns that the original evaluations used an in-progress version of the harness and may not reproduce exactly; that is the likely cause. The gap was not investigated further because a threshold for investigation (one percentage point of accuracy) had been set in advance and was not reached.

One judgment call is recorded. No results are published under the name `pythia-1b`; the published value comes from the run labeled `pythia-1b-bf16`, which the Pythia README identifies as the released model. It is reproduced here at float16 and agrees to within 0.0002.

### C.3 A second use of the anchor: verifying checkpoints

After the defect described in section D.3 was found, the same benchmark was used to confirm that each of the 15 evaluated checkpoints holds the weights of the step its name claims. All eight checkpoints that have a published value for their own step matched it, with differences of at most 0.0002 in accuracy. For the seven without a published value, a weaker check was set in advance: the result should lie between the published values at the nearest published steps. Three passed and four failed (`pythia-70m` at steps 36,000 and 9,000; `pythia-160m` at steps 32,000 and 8,000). The four are reported as failures. The check assumed smooth change between published steps 10,000 apart, and the published curves for these two models are not monotonic at that spacing; checkpoints 1,000 steps apart were found to differ from each other by as much as the misses. All eight neighboring published steps in those two repositories reproduced exactly, and every evaluated weight file is unique among the roughly 155 branches of its repository.

---

## D. Perturbation Study

### D.1 The controlled change

The perturbation is a sensitivity sweep over one variable, numerical precision, at three levels: 16-bit (baseline), 8-bit and 4-bit. Everything else is held fixed: the checkpoints, the 1,000 articles, the code, the batch size and the hardware.

### D.2 Experimental setup

All 45 configurations (five models, three compute budgets, three precisions) ran on the NJIT Wulver cluster in batch mode, one configuration per job, on a 10 GB slice of an NVIDIA A100. Job scripts and logs are in `experiments/wulver/`. The primary budget was also repeated on Google Colab (Tesla T4) as an exploratory check. The 45 runs took 46 minutes of GPU time in total. They required 81 submitted jobs, because 36 were assigned the other GPU slice type and exited at once (see below).

Three measurement choices were made after the protocol was frozen and before any evaluation, and are recorded in the README:

- **Batch size is 1.** In smoke tests on scratch text, 16-bit arithmetic gave slightly different losses at different batch sizes.
- **One platform and one GPU slice type per comparison.** On scratch text, losses differed between Colab and Wulver, and between two Wulver slice types, by up to 0.01. Jobs assigned the other slice type exit and are resubmitted automatically.
- **A non-finite loss is a technical failure.** None occurred.

### D.3 An invalid first run, and its correction

The first full run (code tag `eval-v1`) produced the verdict "untestable with these models", because `pythia-2.8b` had the lowest 16-bit loss at every budget. Its losses were identical at steps 1,000, 256 and 64, which is impossible for different checkpoints. The cause is a defect in the public `pythia-2.8b` repository: 76 of its 154 step branches contain, alongside the correct weights stored as two split files, a single weight file that is a byte-for-byte copy of the final model. The standard loading function prefers the single file, so every early checkpoint silently loaded the final model. The other four model repositories are unaffected.

The loader was corrected to select weight files from the branch's file list and hashes, to refuse any non-final checkpoint whose weights match the final model, and to record the hash of every file loaded. The correction was validated on a different dataset before use: with the corrected loader, `pythia-2.8b` at step 1,000 reproduces its published LAMBADA accuracy (0.0615) to every digit, where the final model scores 0.647. All 45 configurations were then re-run with the corrected code (tag `eval-v2`; the runs record commit `1c9ef2d`, whose evaluation code is identical to the tag). The 36 configurations unaffected by the defect reproduced their first-run losses exactly, document for document. The first run's results and verdict are kept in the repository under `superseded/`. At the time of the correction the 16-bit mean losses had been seen; no 4-bit comparison had been computed.

### D.4 Primary result

At C0, model A is `pythia-410m` and model B is `pythia-1b`.

| | 16-bit loss | 4-bit loss | 4-bit penalty |
|---|---|---|---|
| A: pythia-410m (step 9,000) | 3.1525 | 3.1811 | +0.0287 |
| B: pythia-1b (step 3,000) | 3.3685 | 3.3780 | +0.0095 |
| Difference (A − B) | −0.2161 | −0.1969 | |

| Statistic for d over 1,000 articles | Value |
|---|---|
| Mean | −0.1969 |
| 95% confidence interval | −0.2001 to −0.1937 |
| Standard deviation | 0.0513 |
| Minimum, median, maximum | −0.4088, −0.1971, −0.0517 |
| Articles with d > 0 | 0 of 1,000 |

![**Figure 2.** Mean loss over the 1,000 articles against non-embedding parameters N at 16-bit, 8-bit and 4-bit. Left panel: primary budget C0. Middle and right panels: budgets C0/4 and C0/16 (exploratory). The three precisions nearly coincide except for the smallest models.](assets/loss_vs_size.png)

![**Figure 3.** The 1,000 per-article differences d = (4-bit loss of pythia-410m) − (4-bit loss of pythia-1b) at the primary budget. Solid line: d = 0. Dashed line: mean of d. No article lies above zero.](assets/d_histogram.png)

![**Figure 4.** Quantization penalty (loss at 8-bit or 4-bit minus the 16-bit loss of the same checkpoint) against log10 N along each compute-matched line. Left panel: primary budget C0. Middle and right panels: C0/4 and C0/16 (exploratory).](assets/penalty_vs_logN.png)

### D.5 Exploratory results

These analyses were listed in the protocol as descriptive. They cannot change the verdict.

**Quantization penalty by model, primary budget.** The penalty is the loss at reduced precision minus the 16-bit loss of the same checkpoint.

| Model (checkpoint) | 8-bit penalty | 4-bit penalty |
|---|---|---|
| pythia-70m (step 143,000) | +0.0082 | +0.2037 |
| pythia-160m (step 32,000) | +0.0023 | +0.0542 |
| pythia-410m (step 9,000) | +0.0008 | +0.0287 |
| pythia-1b (step 3,000) | +0.0005 | +0.0095 |
| pythia-2.8b (step 1,000) | +0.0001 | +0.0068 |

The 4-bit penalty falls steadily as model size rises along the compute-matched line. Between A and B the paired difference in 4-bit penalty is +0.0191 per article (95% interval +0.0184 to +0.0199). At 8-bit the penalty is below 0.01 for every model.

**The same model at different points in training.** Each model appears at three checkpoints, one per budget.

| Model | 4-bit penalty at its three checkpoints, earliest to latest |
|---|---|
| pythia-70m | +0.0551 (step 9,000), +0.0842 (36,000), +0.2037 (143,000) |
| pythia-160m | +0.0177 (2,000), +0.0367 (8,000), +0.0542 (32,000) |
| pythia-410m | +0.0081 (512), +0.0136 (2,000), +0.0287 (9,000) |
| pythia-1b | +0.0117 (256), +0.0052 (1,000), +0.0095 (3,000) |
| pythia-2.8b | +0.0079 (64), +0.0031 (256), +0.0068 (1,000) |

For the three smaller models the penalty grows with training. For the two largest, whose earliest checkpoints are almost untrained (losses above 6), there is no clear order.

**Other budgets and 8-bit.** The comparison of section A.5 was repeated at the other budgets and at 8-bit. None of these is a verdict.

| Budget | Precision | A | B | Mean d | 95% interval |
|---|---|---|---|---|---|
| C0 (the verdict) | 4-bit | pythia-410m | pythia-1b | −0.1969 | −0.2001 to −0.1937 |
| C0 | 8-bit | pythia-410m | pythia-1b | −0.2158 | −0.2189 to −0.2126 |
| C0/4 | 4-bit | pythia-160m | pythia-410m | −0.3768 | −0.3808 to −0.3728 |
| C0/4 | 8-bit | pythia-160m | pythia-410m | −0.3989 | −0.4030 to −0.3949 |
| C0/16 | 4-bit | pythia-70m | pythia-160m | −0.1115 | −0.1148 to −0.1083 |
| C0/16 | 8-bit | pythia-70m | pythia-160m | −0.1475 | −0.1507 to −0.1443 |

In every case the best model at 16-bit remains better than the next larger model after quantization.

**Same-story clustering.** After removing, in sample order, every article with a TF-IDF cosine similarity of 0.5 or more to an earlier retained article, 872 of the 1,000 remain. On these the mean of d is −0.1972 (95% interval −0.2006 to −0.1939), unchanged from the primary result.

**Platform.** The ten primary-budget configurations were repeated on Colab. Mean losses agree with Wulver to within 0.0004 for every configuration. For four of the five models the per-article differences are below 0.001; for `pythia-70m` they are larger (standard deviation 0.012 at 16-bit, largest 0.048) while its mean still agrees. The verdict computed from the Colab set is identical: mean d −0.1969, interval −0.2001 to −0.1937.

**Memory.** Peak GPU memory during evaluation, at one article per pass:

| Model at C0 | 16-bit | 8-bit | 4-bit |
|---|---|---|---|
| pythia-410m | 0.99 GB | 0.71 GB | 0.60 GB |
| pythia-1b | 2.13 GB | 1.38 GB | 1.05 GB |

At the 2 GB and 4 GB limits named in the protocol, the lowest-loss configuration is `pythia-410m` at 16-bit whether or not quantization is allowed. Figure 5 shows the whole range. Below 1 GB the picture differs: `pythia-410m` at 8-bit (0.71 GB, loss 3.153) and at 4-bit (0.60 GB, loss 3.181) both have lower loss than the best 16-bit model that fits in the same memory, `pythia-160m` (0.54 GB, loss 3.240). These memory bands were not specified in advance.

![**Figure 5.** Mean loss against peak GPU memory during evaluation (log scale), for every configuration. Marker shape gives the precision; labels name the model at its 16-bit point. Left panel: primary budget C0. Middle and right panels: C0/4 and C0/16 (exploratory).](assets/memory_vs_loss.png)

Two analyses listed in the protocol were not performed for lack of time: the fitted optimum (a parabola in log N) and run-to-run variance using the PolyPythias seeds.

---

## E. Analysis and Outlook

### E.1 Verdict

The claim fails. The interval for the mean of d lies entirely below zero, about 120 standard errors from it, and not one article favors the larger model at 4-bit. The effects that were controlled as possible sources of bias (batch size, platform, GPU slice type) reached 0.01 only on scratch text. On the evaluation articles, two platforms with different GPUs agree to within 0.0004 in every mean and give the same interval. Removing articles about the same story does not change the result.

### E.2 Why it fails

The mechanism that motivated the claim appears in the data with the predicted sign and too little strength. All of what follows is exploratory.

The 4-bit penalty is larger for smaller models on the compute-matched line, as expected: +0.029 for `pythia-410m` against +0.010 for `pythia-1b`, a paired difference of +0.019. That narrows the gap between them from 0.216 to 0.197, about a tenth of what a reversal would require. The same holds at the other budgets, where quantization narrows the gap by 0.023 of 0.400 at C0/4 and by 0.037 of 0.149 at C0/16. The narrowing is always in the predicted direction and never close to enough.

The data also reproduce, in outline, the finding of Kumar et al. that the penalty grows with training: for each of the three smaller models, the 4-bit penalty rises from its earliest checkpoint to its latest. One caution applies. Along a compute-matched line, a smaller model has both fewer parameters and more tokens per parameter, so this design cannot separate the two as causes of its larger penalty.

The plain reading is one of scale. At the three budgets, 4-bit weight quantization costs the best model and its larger neighbor between one and six hundredths of a nat, and 8-bit costs almost nothing. The gap between those two models is between 0.15 and 0.40. For the best size to move, the penalty would have to be several times larger or the loss curve much flatter near its minimum.

### E.3 Where the model, and the method, break

- **Loading by name is not loading by content.** Half the step branches of a widely used public checkpoint repository return the wrong weights through the standard loading call, without an error. The first run of this study was invalidated by it and was caught only because identical losses at different steps are impossible.
- **Early checkpoints are not small-budget models.** A checkpoint taken mid-training has an unfinished learning-rate schedule. `pythia-2.8b` at step 1,000 scores 4.46, worse than every smaller model. Compute matching with checkpoints approximates, and does not equal, training each size to the budget.
- **Small models are volatile between checkpoints.** For `pythia-70m` and `pythia-160m`, LAMBADA results 1,000 steps apart differ by up to 0.07 in accuracy. Each configuration here is a single checkpoint of a single training run, so the confidence interval reflects sampling of articles only.
- **16-bit arithmetic is not exactly reproducible across settings.** Batch size and GPU type each moved losses by up to 0.01 on short scratch text. On the 1,000 articles the means agreed across platforms to within 0.0004, though single articles differed by up to 0.05 for the smallest model. Within one setting, results were identical on repetition.
- **Compute matching is approximate.** Rounding to available checkpoints leaves `pythia-1b` at 89% of the target compute at C0.

### E.4 Limitations

One quantization method was tested, without calibration or retraining. The test compares A only with the next larger model and one dataset of longer news articles in English. The rule does not test whether a model smaller than A becomes best at 4-bit. Four checkpoints could not be confirmed against published values (section C.3). The dataset card states no license; the text was used for evaluation only and is not stored in the repository.

### E.5 Outlook

The negative result is specific: at 4 bits, on this family, quantization is too gentle to change which size is best for a given training budget. Three directions follow.

1. **Harsher compression.** At 3 or 2 bits, or with pruning, penalties are much larger and may depend more strongly on tokens per parameter. The pipeline built here would test that with a change to one setting.
2. **The memory-constrained question.** The original Milestone 2 framing asked what is best under a fixed inference memory budget. That is a different comparison, between a larger quantized model and a smaller unquantized one of equal memory, and it has direct use in choosing models for phones and embedded devices. The exploratory memory results point the same way: below 1 GB, a quantized `pythia-410m` has lower loss than any 16-bit model that fits in the same memory. That comparison deserves its own pre-registered test, with memory limits fixed in advance.
3. **Checkpoint integrity as a routine step.** The audit written for this project (hash uniqueness across branches, and reproduction of a published number per checkpoint) is general. Any study that uses intermediate checkpoints from a public repository could run it first.

A further observation concerns method. Fixing the claim, the sample and the verdict rule before the first evaluation, and recording that in version control, made a failed claim straightforward to report and made a serious defect recoverable without any change to the rules.

---

## References

[1] S. Biderman et al., "Pythia: A suite for analyzing large language models across training and scaling," 2023, *arXiv:2304.01373*.

[2] L. Gao et al., "The Pile: An 800GB dataset of diverse text for language modeling," 2020, *arXiv:2101.00027*.

[3] J. Hoffmann et al., "Training compute-optimal large language models," in *Proc. 36th Conf. Neural Inf. Process. Syst.*, New Orleans, LA, USA, Nov. 28–Dec. 9, 2022, pp. 30016–30030.

[4] T. Kumar et al., "Scaling laws for precision," 2024, *arXiv:2411.04330v2*.

[5] T. Dettmers, M. Lewis, Y. Belkada, and L. Zettlemoyer, "LLM.int8(): 8-bit matrix multiplication for transformers at scale," 2022, *arXiv:2208.07339*.

[6] T. Dettmers, A. Pagnoni, A. Holtzman, and L. Zettlemoyer, "QLoRA: Efficient finetuning of quantized LLMs," 2023, *arXiv:2305.14314*.

[7] Y. Li, F. Guerin, and C. Lin, "LatestEval: Addressing data contamination in language model evaluation through dynamic and time-sensitive test construction," in *Proc. AAAI Conf. Artif. Intell.*, vol. 38, no. 17, 2024, pp. 18600–18607.

## Appendix: record of the protocol

| Tag or commit | Hash | Meaning |
|---|---|---|
| `prereg-frozen` | a7de0329228f7494feb8bb3b08fe1b55e80d3ad3 | Protocol fixed; never edited afterwards |
| `eval-v1` | b82835fa01ca2cbfce798b4db6d743b70fa48f50 | First evaluation code; results superseded |
| `eval-v2` | e4fcbec7b1e9904b75fc8c5a88299a199ee32908 | Corrected evaluation code |
| results | 1c9ef2d | Commit recorded in all 45 results files; evaluation code identical to `eval-v2` |

### Mean loss for all 45 configurations

| Budget | Model | Step | Precision | Mean loss | Perplexity | Penalty vs 16-bit | Peak inference memory (GB) |
|---|---|---|---|---|---|---|---|
| C0 | 70m | 143000 | 16-bit | 3.7091 | 40.82 |  | 0.37 |
| C0 | 70m | 143000 | 8-bit | 3.7173 | 41.15 | +0.0082 | 0.35 |
| C0 | 70m | 143000 | 4-bit | 3.9128 | 50.04 | +0.2037 | 0.35 |
| C0 | 160m | 32000 | 16-bit | 3.2401 | 25.54 |  | 0.54 |
| C0 | 160m | 32000 | 8-bit | 3.2424 | 25.59 | +0.0023 | 0.46 |
| C0 | 160m | 32000 | 4-bit | 3.2942 | 26.96 | +0.0542 | 0.43 |
| C0 | 410m | 9000 | 16-bit | 3.1525 | 23.39 |  | 0.99 |
| C0 | 410m | 9000 | 8-bit | 3.1533 | 23.41 | +0.0008 | 0.71 |
| C0 | 410m | 9000 | 4-bit | 3.1811 | 24.07 | +0.0287 | 0.60 |
| C0 | 1b | 3000 | 16-bit | 3.3685 | 29.04 |  | 2.13 |
| C0 | 1b | 3000 | 8-bit | 3.3690 | 29.05 | +0.0005 | 1.38 |
| C0 | 1b | 3000 | 4-bit | 3.3780 | 29.31 | +0.0095 | 1.05 |
| C0 | 2.8b | 1000 | 16-bit | 4.4596 | 86.46 |  | 5.48 |
| C0 | 2.8b | 1000 | 8-bit | 4.4597 | 86.46 | +0.0001 | 3.14 |
| C0 | 2.8b | 1000 | 4-bit | 4.4664 | 87.04 | +0.0068 | 2.13 |
| C0/4 | 70m | 36000 | 16-bit | 3.6665 | 39.12 |  | 0.37 |
| C0/4 | 70m | 36000 | 8-bit | 3.6696 | 39.24 | +0.0031 | 0.35 |
| C0/4 | 70m | 36000 | 4-bit | 3.7508 | 42.55 | +0.0842 | 0.35 |
| C0/4 | 160m | 8000 | 16-bit | 3.4015 | 30.01 |  | 0.54 |
| C0/4 | 160m | 8000 | 8-bit | 3.4030 | 30.06 | +0.0015 | 0.46 |
| C0/4 | 160m | 8000 | 4-bit | 3.4382 | 31.13 | +0.0367 | 0.43 |
| C0/4 | 410m | 2000 | 16-bit | 3.8014 | 44.76 |  | 0.99 |
| C0/4 | 410m | 2000 | 8-bit | 3.8020 | 44.79 | +0.0006 | 0.71 |
| C0/4 | 410m | 2000 | 4-bit | 3.8150 | 45.38 | +0.0136 | 0.60 |
| C0/4 | 1b | 1000 | 16-bit | 4.3812 | 79.93 |  | 2.13 |
| C0/4 | 1b | 1000 | 8-bit | 4.3816 | 79.96 | +0.0004 | 1.38 |
| C0/4 | 1b | 1000 | 4-bit | 4.3863 | 80.34 | +0.0052 | 1.05 |
| C0/4 | 2.8b | 256 | 16-bit | 6.4836 | 654.29 |  | 5.48 |
| C0/4 | 2.8b | 256 | 8-bit | 6.4838 | 654.43 | +0.0002 | 3.14 |
| C0/4 | 2.8b | 256 | 4-bit | 6.4867 | 656.35 | +0.0031 | 2.13 |
| C0/16 | 70m | 9000 | 16-bit | 3.7646 | 43.15 |  | 0.37 |
| C0/16 | 70m | 9000 | 8-bit | 3.7663 | 43.22 | +0.0017 | 0.35 |
| C0/16 | 70m | 9000 | 4-bit | 3.8197 | 45.59 | +0.0551 | 0.35 |
| C0/16 | 160m | 2000 | 16-bit | 3.9135 | 50.08 |  | 0.54 |
| C0/16 | 160m | 2000 | 8-bit | 3.9139 | 50.09 | +0.0003 | 0.46 |
| C0/16 | 160m | 2000 | 4-bit | 3.9312 | 50.97 | +0.0177 | 0.43 |
| C0/16 | 410m | 512 | 16-bit | 5.7842 | 325.12 |  | 0.99 |
| C0/16 | 410m | 512 | 8-bit | 5.7842 | 325.12 | +0.0000 | 0.71 |
| C0/16 | 410m | 512 | 4-bit | 5.7923 | 327.77 | +0.0081 | 0.60 |
| C0/16 | 1b | 256 | 16-bit | 6.2859 | 536.93 |  | 2.13 |
| C0/16 | 1b | 256 | 8-bit | 6.2860 | 537.03 | +0.0002 | 1.38 |
| C0/16 | 1b | 256 | 4-bit | 6.2976 | 543.25 | +0.0117 | 1.05 |
| C0/16 | 2.8b | 64 | 16-bit | 8.0914 | 3266.41 |  | 5.48 |
| C0/16 | 2.8b | 64 | 8-bit | 8.0916 | 3267.05 | +0.0002 | 3.14 |
| C0/16 | 2.8b | 64 | 4-bit | 8.0993 | 3292.16 | +0.0079 | 2.13 |
