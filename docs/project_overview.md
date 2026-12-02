# Precursor signals of emergent capabilities: project overview

Prepared for Prof. MacCormick.

How to read the citations: every number is followed by the file it came from, in parentheses. Paths are relative to the repository root. "config.json" or "metrics.csv" means the files inside a run directory `runs/<timestamp>-<experiment_name>/`. Where two files disagree I use the one closer to the data and say so; every such case is also listed in `logs/overview_checklist.md`.

---

## 0. Summary

**Question.** Induction-head formation, grokking and in-context learning (ICL: answering from examples given in the prompt rather than from what is stored in the weights) each show up in training as a sudden jump in accuracy. I asked whether there is one measurable internal signal that changes *before* the jump, in the same direction, in all three (docs/hypothesis.md).

**What I did.** I trained the course model `TinyTransformerLM` from scratch on three synthetic tasks, one per phenomenon, and saved a checkpoint every 10 steps (induction, ICL) or every 100 steps (grokking) (configs/*_v1.json). Before opening any internal signal, I wrote and fixed a pre-registration. It fixes six candidate signals, an onset rule, a precursor rule, a cross-task rule, no-jump controls and stress tests (docs/hypothesis.md). I then ran a first batch of seeds, a confirmation batch with new seeds, 15 control runs, a sensitivity grid over the analysis parameters, and two stress tests: a different architecture for grokking and different learning rates for induction and ICL (logs/confirmation_results.md, logs/stress_results.md).

**What I found.** No signal met the pre-registered definition of a shared precursor, in either batch or in any variant of the sensitivity grid (logs/confirmation_results.md, logs/sensitivity_results.md, logs/sensitivity_batch2.md). Of the 18 signal × task cells, 8 were precursors in both batches. Only 2 of those also passed the controls: mean attention entropy in ICL and in grokking (logs/confirmation_results.md). Entropy falls before the jump in ICL and rises before it in grokking, so even this pair does not move in one direction (logs/confirmation_results.md). Most signals that looked like precursors in induction also "led" an arbitrary anchor step in shuffled-target runs that never learn, so I read them as generic training drift. Under the literal decision rules, the outcome conditions met are "Partial" and also "Inconclusive". The pre-registration did not rank the two labels. A later clarification, written after I had seen the results and labelled post hoc, makes Partial the headline (docs/hypothesis.md, deviations 7–8). In the grokking stress configuration with 2 layers and width 64, attention entropy was no longer a precursor (logs/stress_results.md), which weakens the one surviving result. The positive control behaved as intended in every run where it is defined (26 of 26) (logs/precursor_results.md, logs/confirmation_results.md, logs/stress_results.md).

**Status.** All pre-registered analyses (main, confirmation, controls, S1–S4) are done. Four paper figures have also been made (logs/activity_log.md; logs/paper_figures_report.md). One observation is unexplained: every grokking run in the second batch jumped later than every run in the first batch (logs/run_results.md, logs/confirmation_results.md).

**Next.** Resolve or document the batch-2 grokking delay, write up the negative or partial result, and, only as labelled exploratory work, look at why entropy behaves differently in grokking (Section 9).

---

## 1. Research question and hypothesis

**What "precursor" means here.** A precursor is a scalar computed from a checkpoint, such as a weight norm or an attention statistic. It must leave its early-training range at a definite step (its *onset*), stay out of that range until the behavioural jump, and do so early enough to be resolved by the checkpoint spacing (docs/hypothesis.md). The claim is purely temporal: the signal moves first. It says nothing about the signal causing the jump (Section 8).

**Pre-registered hypothesis.** "Do induction-head formation, grokking and ICL emergence share a common internal precursor: a measurable signal that changes before the accuracy jump, in the same direction, in all three tasks?" (docs/hypothesis.md). The document fixes the main metric per task, the jump time, six candidate signals, a positive-control signal, the onset rule, the decision rules, the controls and four stress tests (S1–S4). Section 5 describes each of these.

**When it was fixed.** The pre-registration was fixed after the batch-1 behavioural results and before any internal signal was computed. Its header says that only accuracy curves and the jump table had been seen at that point (docs/hypothesis.md). Two records agree with this: the 14 batch-1 `signals.csv` files were all written after the pre-registration was fixed, and the activity log says the hypothesis was fixed "before looking at any internal signals", with the next step being to "compute the signals for the 14 runs" (logs/activity_log.md). Later changes appear under "Deviations and clarifications" (Section 5.9).

---

## 2. Model

`TinyTransformerLM` is the decoder-only transformer from the course repository (README.md), with the tokenizer pipeline removed. I changed it to return per-head attention weights and the residual stream on request and to skip unsupervised positions in the loss (logs/activity_log.md; transformer_model.py).

**Architecture** (transformer_model.py):

- A learned token embedding plus a learned absolute positional embedding (`nn.Embedding(block_size, n_embd)`). There are no sinusoidal or rotary encodings.
- `n_layers` pre-LN blocks (pre-LayerNorm: the norm is applied to the input of each sublayer). Each block computes x ← x + Attn(LN(x)), then x ← x + MLP(LN(x)). Attention is `nn.MultiheadAttention` with a causal mask. The MLP (multilayer perceptron) is Linear → ReLU → Linear with hidden width `mlp_multiplier × n_embd`.
- A final LayerNorm, then an untied linear unembedding with bias to vocabulary logits.
- No dropout. The loss is cross-entropy with `ignore_index = IGNORE_INDEX = −100`.
- The context length equals the task's `block_size`, and the vocabulary size comes from the task (Section 3).

The residual stream returned for analysis is a list: the embedding output, then the output of each block. The "final residual" `resid{L}` used by the signals is therefore the output of the last block *before* the final LayerNorm (transformer_model.py; logs/precursor_results.md §8 item 2).

**Parameter counts.** I computed these by instantiating `TinyTransformerLM` from transformer_model.py with each configuration's model block and the task's `vocab_size` and `block_size`, then summing `numel()` over all parameters. The same quantity is printed by train_transformer.py at the start of every run. The first three agree with the approximate figures in logs/activity_log.md (about 110k, 106k and 228k).

| Configuration (used in) | Layers | Heads | Width `n_embd` | MLP hidden | Context length | Vocabulary | Parameters |
|---|---|---|---|---|---|---|---|
| Induction (main, controls, S4) | 2 | 4 | 64 | 256 | 31 | 64 | 110,336 |
| ICL (main, controls, S4) | 2 | 4 | 64 | 256 | 17 | 40 | 106,344 |
| Grokking (main, controls) | 1 | 4 | 128 | 512 | 3 | 114 | 228,210 |
| Grokking S3 (2 layers, width 64) | 2 | 4 | 64 | 256 | 3 | 114 | 114,994 |

Sources: layer, head, width and multiplier values are from configs/*_v1.json and the S3 runs' config.json. Context length and vocabulary are computed from tasks/*.py. The parameter count is computed from transformer_model.py.

The main grokking model has a different shape (1 layer, width 128) from the induction and ICL models (2 layers, width 64). The pre-registration lists this as a known limitation, and stress test S3 was designed to address it (docs/hypothesis.md).

---

## 3. Tasks and training data

All three tasks follow one convention. `y[b, t]` is the target for the prediction made at position `t`, already shifted by the task, and `y = −100` (`IGNORE_INDEX`) marks a position that is not supervised (README.md; CLAUDE.md; transformer_model.py). Data are generated on the fly, so there are no data files (logs/activity_log.md).

The trainer draws training batches from a `torch.Generator` seeded with the run seed. This stream is separate from the generator that initialises the model (train_transformer.py; seed_utils.py). Each task builds its fixed evaluation sets from a second generator seeded with `seed + 1`, so changing the seed also changes the held-out set, the grokking split and the ICL fixed mapping (tasks/*.py; README.md). Accuracy is the mean over supervised positions only (train_transformer_helpers.py, `evaluate`). The internal signals are computed on a fixed probe batch of the first 256 sequences of an evaluation set (checkpoints_analysis/analyze.py, `probe_size=256`).

### 3.1 Induction (tasks/induction_task.py)

A sequence of `half_len = 16` distinct tokens is drawn from a vocabulary of 64 and shown twice. The input is the 32-token sequence without its last token, so the context length is 31. The target is the sequence shifted by one, and the first 16 targets are set to −100, leaving 15 supervised positions in the second copy (configs/induction_v1.json; tasks/induction_task.py). Example from the activity log: `41 7 59 12 30 3 22 48 15 60 9 35 27 52 18 1 | 41 7 59 12 30 3 22 48 15 60 9 35 27 52 18` → next token `1` (logs/activity_log.md). Every training step samples 64 new sequences. The held-out metric is `heldout_acc` on a fixed set of 512 sequences (configs/induction_v1.json). I chose this task because the second copy can only be predicted by looking up what followed the same token the first time, which is the standard setting in which induction heads form (logs/activity_log.md).

### 3.2 Grokking (tasks/grokking_task.py)

The input is `[a, b, =]` with a, b ∈ {0,…,112} and `=` as token 113, so the vocabulary is 114 and the context length 3. The targets are −100 everywhere except the last position, which holds (a + b) mod 113 (configs/grokking_v1.json; tasks/grokking_task.py). Example: `17 95 =` → `112` (logs/activity_log.md). All 113² = 12,769 pairs are shuffled once per seed. The first 30% are the training set and the rest the validation set: 3,830 training and 8,939 validation pairs, computed from tasks/grokking_task.py. Because the configured batch size of 100,000 exceeds the training-set size, every step is a full-batch step (configs/grokking_v1.json; tasks/grokking_task.py). The held-out metric is `val_acc`. I chose modular addition with a small training fraction and strong weight decay because it gives the classic delayed generalisation: training accuracy saturates long before validation accuracy (logs/activity_log.md). The probe batch is the first 256 validation pairs (tasks/grokking_task.py; checkpoints_analysis/analyze.py).

### 3.3 In-context learning (tasks/icl_task.py)

Each sequence has 8 (item, label) pairs followed by a query item. There are 32 items (tokens 0–31) and 8 labels (tokens 32–39), so the vocabulary is 40 and the context length 17 (configs/icl_v1.json; tasks/icl_task.py). Context items are drawn with replacement, and the query is one of the context items. Only the last position is supervised, with the query's label. With probability `icl_fraction = 0.5` a sequence uses a fresh random item→label mapping that can only be read from the context. Otherwise it uses one fixed global mapping per seed, which the weights can memorise (in-weights learning) (configs/icl_v1.json; tasks/icl_task.py). Example: `5 35 | 19 32 | 5 35 | 2 38 | 27 35 | 11 39 | 19 32 | 30 33 | 19` → `32` (logs/activity_log.md). Every step samples 64 new sequences. The held-out metric is `fresh_map_acc` on 512 fixed fresh-mapping sequences. A matching `fixed_map` set measures in-weights learning (tasks/icl_task.py). Chance is 1/8 = 0.125 (logs/run_results.md). I chose the task to separate context-based from weight-based answering. As I noted at the time, the fresh-mapping version is essentially the same lookup as induction, so agreement between induction and ICL is less informative than agreement with grokking (logs/activity_log.md; docs/hypothesis.md, Known limitations).

---

## 4. Training setup

### 4.1 Locked configuration

The optimiser is AdamW (Adam with decoupled weight decay) over all parameters, with linear learning-rate warmup when `warmup_steps > 0`, and gradient-norm clipping when `grad_clip > 0` (train_transformer.py).

| Setting | Induction | ICL | Grokking |
|---|---|---|---|
| Learning rate | 0.0003 | 0.001 | 0.001 |
| Training steps | 2000 | 3000 | 15000 |
| Batch size | 64 | 64 | 100000 (full batch, 3,830 pairs) |
| Warmup steps | 0 | 0 | 100 |
| Weight decay | 0.01 | 0.01 | 1.0 |
| Adam betas (β1, β2) | 0.9, 0.999 | 0.9, 0.999 | 0.9, 0.98 |
| Gradient clipping | 0 (off) | 0 (off) | 0 (off) |
| Evaluation interval | 10 | 10 | 100 |
| Checkpoint interval (dense, until end) | 10 | 10 | 100 |
| Checkpoints per run | 201 | 301 | 151 |
| Seeds, batch 1 | 1–5 | 1–5 | 1–4 (5 excluded) |
| Seeds, batch 2 | 6–10 | 6–10 | 6–10 |
| Control seeds | 101–103 | 101–103 | 101–103 |
| Stress seeds | 201–203 (S4) | 201–203 (S4) | 201–203 (S3) |

Sources: configs/induction_v1.json, configs/icl_v1.json and configs/grokking_v1.json for the hyperparameters. The checkpoint counts are from logs/run_results.md. Seeds come from each run's config.json, as listed in logs/confirmation_results.md and logs/stress_results.md. The training-set size is computed from tasks/grokking_task.py. A script compared every `*_main` config.json with the locked file and found no difference apart from `seed` (logs/run_results.md, "Settings per task"). I made the same comparison for all 64 run directories while writing this overview. The overrides used for the controls and stress runs are listed in Section 6.

### 4.2 Changes along the way, and why

These are in chronological order. Where the logs record a decision but not its reason, I say so instead of reconstructing one.

1. **Repository conversion.** I started from the course repository and removed the tokenizer and text pipeline. I made the model return attention weights and residuals, made the loss skip −100 positions, fixed a seeding bug in the original, and wrote the three task generators and the checkpoint and signal pipeline (logs/activity_log.md).

2. **Move to W&B tracking.** Training metrics and per-checkpoint signals are logged to Weights & Biases (W&B) and grouped by experiment name so seeds overlay. Local `metrics.csv` and `signals.csv` files are kept as a backup (tracking.py; README.md). W&B's `run.history()` downsamples to about 500 points, so all analysis reads either the full history through `scan_history()` or, as the project rules now require, the local CSV files (README.md; CLAUDE.md). The first plots used W&B's default x-axis, where one unit is one evaluation rather than one step, and I then switched every panel to the `step` axis (logs/activity_log.md).

3. **First full runs and the choice of step counts.** At the original settings, induction (10,000 steps, evaluation every 100) reached held-out accuracy 1.0 by about step 200. ICL (10,000 steps) jumped from a plateau of about 0.3 to 1.0 by about step 1000. Grokking (30,000 steps) jumped in validation accuracy between about 9,000 and 11,500 and was done by about 12,300, and everything was flat after about 12,500 (logs/activity_log.md; the step and evaluation settings are from the config.json of these first full runs). My conclusion was that the induction and ICL jumps were covered by only a few measurements and that grokking ran far longer than needed. I decided to evaluate and checkpoint every 10 steps in shorter induction and ICL runs, and to cut grokking to 15,000 steps (logs/activity_log.md). The next exploratory runs used the eventual step counts: induction 2000 steps with interval 10, ICL 3000 steps with interval 10, and grokking 15000 steps with warmup 100 (config.json of those runs). The logs do not say why exactly 2000 and 3000 were chosen.

4. **Induction learning rate.** The early induction runs used a learning rate of 0.001. The last exploratory induction run, just before the configurations were locked, used 0.0003, and the locked configuration keeps 0.0003 (config.json of those runs; configs/induction_v1.json). **No source file records the reason for this change.** The stress test S4 later re-ran induction at 0.001, and there the jump came at t50 = 100–110 steps with only 3 checkpoints in the reference window (logs/stress_results.md). That is consistent with wanting a later, better-resolved jump at 0.0003, but this is my reading and not a recorded decision.

5. **Warmup and gradient clipping for the grokking training spikes.** In the first grokking run, training accuracy collapsed several times between steps of about 700 and 2000 (once down to about 0.05), and there was a smaller dip in both training and validation accuracy around step 12,200. I attributed this to optimiser instability and planned to "add optional LR warmup (and grad clipping if needed)" (logs/activity_log.md). Three runs tested this, in this order. The first was a 300-step smoke test with warmup 100. The second ran 15,000 steps with warmup 100 and no clipping, and its final validation accuracy was 1.0 (metrics.csv). The third ran 12,000 steps with warmup 100 and clipping at norm 1.0, and its validation accuracy at step 12,000 was 0.785 (metrics.csv). The locked configuration keeps warmup at 100 and turns clipping off (configs/grokking_v1.json). **The logs record neither the comparison between these runs nor the reason for the decision.** The pre-registration still lists "training spikes and a staircase in validation accuracy" as a known limitation of grokking (docs/hypothesis.md), which suggests that warmup did not remove them entirely.

6. **Configurations locked.** I then locked the values in Section 4.1 and renamed the experiments to `*_main` (configs/*_v1.json). The configuration files must not be edited after this, and all experiments since then use command-line overrides (CLAUDE.md).

7. **Determinism checks.** **I found no record of a determinism check in any source file**: not in the activity log, the reports or the tests. The code seeds Python, NumPy and PyTorch, including CUDA, and uses a separate seeded generator for batches (seed_utils.py; train_transformer.py). It does not call `torch.use_deterministic_algorithms` and does not fix the device, which is `"auto"` (configs/*_v1.json). Bit-exact reproduction of a run has therefore not been demonstrated.

8. **Incomplete grokking seed 5.** The run stopped near step 4,500 when the disk filled. It has no `metrics.csv`, only 46 of the expected 151 checkpoint files, and a zero-byte checkpoint at step 4,500 (logs/run_results.md). I renamed the directory with an `_INCOMPLETE` suffix and excluded it before the pre-registration, which freezes the data as 14 runs (docs/hypothesis.md, "Data (frozen)"). The jump-detection script still lists it so the exclusion is visible (logs/activity_log.md). It was not re-run, and batch 2 has 5 grokking seeds (6–10) (logs/confirmation_results.md).

9. **Jump detection and the replacement for "t10".** The first version of `checkpoints_analysis/jump_detection.py` reported t10, t50, t90 and the width t90 − t10 for each run (logs/activity_log.md). ICL fresh-map accuracy is already at or above 0.1 at step 10, because chance is 0.125, so t10 and the width carry no information for ICL (logs/run_results.md, Caveats). I dropped t10 and the width for ICL and added the *rise time*, t90 − t50, for all three tasks as the measure of how sharp the transition is. I also added first-crossing versions of every threshold as a sensitivity check (logs/activity_log.md). The two definitions agree for every induction and ICL seed and differ only for grokking seeds 1 and 3 (logs/run_results.md).

10. **Pre-registration, then the shuffled-target option.** After the jump table was complete, I wrote the pre-registration (Section 1) and ran the batch-1 signal analysis. For control C2, which needs targets permuted across the batch at every step, I then added `training.shuffle_targets` to the trainer (train_transformer.py; train_transformer_helpers.py) before running the controls and the confirmation batch.

11. **Python version for the later analyses.** Matplotlib does not import under the default Python 3.14 on my machine because a package file was overwritten. The stress analysis and the paper figures were therefore run with Python 3.13.4 and NumPy 2.3.4 (logs/activity_log.md; logs/stress_results.md). The main and confirmation analyses had used Python 3.14.3 and NumPy 2.5.5 (logs/precursor_results.md; logs/confirmation_results.md). The sensitivity script's default run reproduced logs/sensitivity_results.md apart from the version-control provenance lines (logs/activity_log.md).

---

## 5. Analysis method

Everything in this section was fixed in docs/hypothesis.md before signals were opened, unless it is marked as a deviation. The implementation is `checkpoints_analysis/precursor_analysis.py`. The confirmation, sensitivity and stress scripts reuse its functions unchanged (logs/confirmation_results.md §10; logs/stress_results.md §7).

### 5.1 Jump time

The main metric is `heldout_acc` for induction, `fresh_map_acc` for ICL and `val_acc` for grokking. **t50** is the first evaluated step after which the metric stays at or above 0.5 at every later evaluation until the end of the run. t90 is defined the same way with 0.9. The pre-registered sensitivity checks are the first crossing of 0.5 and t90 (docs/hypothesis.md; logs/run_results.md).

### 5.2 Candidate signals

Each signal is computed on the fixed probe batch at every checkpoint. L is the number of layers, and the final residual is `resid{L}` (docs/hypothesis.md; code in checkpoints_analysis/representation_stats.py and attention_stats.py).

1. **Total weight norm** (`weight_norm_total`): the L2 norm of all model parameters taken together.
2. **Effective rank of the final residual** (`resid{L}_eff_rank`): the exponential of the entropy of the normalised singular values of the centred final-residual activations, over all probe positions.
3. **Participation ratio of the final residual** (`resid{L}_part_ratio`): (Σλ)²/Σλ² over the eigenvalues λ of the activation covariance. It is a second count of how many dimensions the representation uses.
4. **Representation change** (1 − `resid{L}_cka_prev`): one minus the linear CKA (centred kernel alignment, a similarity measure invariant to rotation and scaling) between the final-residual activations at this checkpoint and at the previous checkpoint, on the same inputs.
5. **Mean attention entropy**: the entropy of each head's attention distribution, averaged over queries, then averaged over all heads in all layers.
6. **Maximum previous-token score**: for each head, the mean attention from position q to position q − 1, then the maximum over all heads.

**Positive control** (`attn_max_pattern`, defined only for induction and ICL): the maximum over heads of the mean attention mass placed on the keys that the task's mechanism should attend to. In induction this is the token after the earlier occurrence of the current token, which is the standard induction score. In ICL it is the label positions that follow earlier occurrences of the query item (tasks/induction_task.py; tasks/icl_task.py; attention_stats.py). This score should not lag accuracy, and if it did, the detector or the probe would be suspect (docs/hypothesis.md).

Per-head values, per-block weight norms, gradient norm and grokking spike events were declared exploratory and are excluded from the main claim (docs/hypothesis.md). None of them has been analysed.

### 5.3 Onset rule

For each signal and run (docs/hypothesis.md):

1. Smooth with a rolling median over 5 checkpoints.
2. Define the reference window as the checkpoints between 5% and 30% of t50. Take its median m and a robust spread σ = 1.4826 × MAD (median absolute deviation), with a small floor.
3. The onset t_on is the earliest checkpoint after the reference window from which the smoothed signal stays outside m ± 3σ until t50.
4. If the signal is inside the band just before t50, there is no onset. The direction is the sign of (signal at t50 − m).

The **lead** is t50 − t_on, and the **normalised lead** is lead / t50.

The script records two implementation details that the pre-registration does not specify (logs/precursor_results.md §8). The rolling median is *centred*, so each smoothed value uses the next two checkpoints. The rule "inside the band at t50" was implemented literally, and because of the minimum lead (Section 5.4) it gives the same qualification results as "just before t50".

### 5.4 Precursor rule (per task)

A run **qualifies** if the signal has an onset and its lead is at least the minimum meaningful lead. The minimum is max(2 × checkpoint interval, 5% of that run's t50), with intervals of 10 for induction and ICL and 100 for grokking. A signal is a **precursor in a task** if it qualifies in all seeds but one (4 of 5, or 3 of 4) and the qualifying seeds agree in direction (docs/hypothesis.md; logs/precursor_results.md §8 item 11).

### 5.5 Shared-precursor rule and decision rules

A signal is a **shared precursor** if it is a precursor in all three tasks, is specific (Section 5.6) in all three, has the same direction in all three, and its median normalised leads are within a factor of 3 of each other. The pre-registered outcome labels are as follows (docs/hypothesis.md):

- **Supports:** at least one shared precursor.
- **Partial:** a signal qualifies in induction and ICL only, or in only two tasks.
- **Refutes** (within this signal list and setup): no signal qualifies in two or more tasks, or every candidate is non-specific.
- **Inconclusive:** a signal fails by one seed, or a control reaches 50% accuracy, or the result flips across the sensitivity grid. This triggers the extra-seed rule (S2).

The pre-registration also asks for the per-task Spearman correlation between onset step and t50 across seeds, as a descriptive statistic (docs/hypothesis.md).

### 5.6 Controls

These are no-jump runs, used to test whether a signal's "onset" is specific to the jump or happens anyway during training (docs/hypothesis.md):

- **C1, natural no-jump:** grokking with weight decay 0, and ICL with `icl_fraction = 0` (fixed mapping only, so the fresh-mapping metric has nothing to learn from). There is no C1 for induction.
- **C2, shuffled targets:** all three tasks, with targets permuted across the batch at every step, so no input–target structure can be learned.
- Three seeds each (101–103), with the same steps and checkpoints as the main runs.

Controls have no t50, so each is anchored at the batch-1 mean t50 (296, 816 and 7525), snapped to the nearest checkpoint (300, 820 and 7500), and given the same onset rule (deviation 5; logs/confirmation_results.md). A signal is **non-specific** for a task if it has a counting onset in at least 2 of 3 seeds of either control type (deviation 6).

### 5.7 Confirmation batch, stress tests and sensitivity grid

- **S2, extra-seed rule / confirmation batch.** If the outcome was Inconclusive, or a signal qualified in 2 of 3 tasks, seeds 6–10 were to be run on all three tasks before concluding (docs/hypothesis.md). Batch 1 triggered this rule because participation ratio was a precursor in exactly two tasks (logs/precursor_results.md §4). Deviation 1 then fixed that batch 2 is analysed separately with the same rules and that a signal is **confirmed** only if it is a precursor in both batches.
- **S1, sensitivity grid.** The onset analysis is re-run with one parameter changed at a time: smoothing window 3 or 9, band 2σ or 5σ, reference window 5–15% or 10–40%, first-crossing t50, and minimum lead 2% or 10%. That is 9 variants, with no new training (docs/hypothesis.md; logs/sensitivity_results.md).
- **S3, architecture match.** Grokking with 2 layers and width 64, 3 seeds (docs/hypothesis.md).
- **S4, hyperparameters.** Induction at learning rate 0.001 and ICL at 0.0003, 3 seeds each (docs/hypothesis.md).

### 5.8 What remained ambiguous in the rules

The confirmation report lists five ambiguities and does not choose between readings (logs/confirmation_results.md §8). (i) "Qualifies" in Partial and Refutes could mean confirmed and specific (reading A) or only confirmed (reading B). (ii) The labels are not ranked when more than one applies. (iii) "A control reaches 50%" could mean touching 0.5 or staying above it. (iv) It is not stated which batch or signals "fails by one seed" and "flips across the grid" refer to. (v) Inconclusive triggers S2, but S2 had already been run. For 3-seed stress runs, "all but one" could mean 2 of 3 (reading A) or 3 of 3 (reading B) (logs/stress_results.md §6).

### 5.9 Deviations and clarifications

| # | Content (short) | Written relative to the data |
|---|---|---|
| 1 | Seeds 1–5 (1–4 grokking) are batch 1. Seeds 6–10 are batch 2, analysed alone with the same rules. Confirmed = precursor in both | After the batch-1 signals were seen; stated as before any batch-2 or control analysis |
| 2 | Onsets pinned at the first checkpoint after the reference window are reported as "window-limited" (WL), and their leads are lower bounds | Same as 1 |
| 3 | Exploratory reading aid: compare each lead with the rise time t90 − t50 | Same as 1 |
| 4 | A control is valid only if its metric never *stays* ≥ 0.5 | Same as 1 |
| 5 | Controls anchored at the batch-1 mean t50 (296/816/7525), snapped to a checkpoint, with the same onset rule | Same as 1 |
| 6 | Non-specific = counting onset in ≥ 2 of 3 seeds of either control type | Same as 1 |
| 7 | "Qualifies" in Partial/Refutes reported under readings A and B; both give Partial | **After** seeing logs/confirmation_results.md (post hoc) |
| 8 | If Partial and Inconclusive are both met, Partial is the headline and the Inconclusive triggers are limitations | **After**, post hoc |
| 9 | Any analysis not in the pre-registration is exploratory and cannot change the label | **After**, post hoc |
| 10 | S3/S4 reported under both 3-seed readings and do not change the label. A claim that fails in a stress config is a limitation of that claim | **After**, post hoc. The stress report was generated before this text existed (logs/stress_results.md provenance shows no change to docs/hypothesis.md) |

Source: docs/hypothesis.md, which groups the deviations into the two stages shown.

Deviations 1–6 were fixed before the confirmation and control report was generated, but after the batch-2 and control signal files had been computed. The activity log says the control rules were fixed "before looking at them" (logs/activity_log.md). The records cannot show independently that the text was written before those files were opened. Deviations 7–10 were written after the confirmation and stress reports, and the pre-registration labels them as post hoc.

---

## 6. Experiments run

| Group | Task | Experiment name | Seeds | Runs | Overrides from locked config | Purpose |
|---|---|---|---|---|---|---|
| Exploratory (pre-lock) | all three | `*_v1` | 1234 | 10 | various (Section 4.2) | find settings that give a clean jump |
| Main batch 1 | induction / ICL / grokking | `*_main` | 1–5 / 1–5 / 1–4 | 14 analysed (+1 excluded) | none | pre-registered main analysis |
| Main batch 2 (S2) | induction / ICL / grokking | `*_main` | 6–10 each | 15 | none | confirmation batch |
| Control C1 | grokking | `grokking_ctrl_wd0` | 101–103 | 3 | `weight_decay=0` | natural no-jump |
| Control C1 | ICL | `icl_ctrl_fixedonly` | 101–103 | 3 | `icl_fraction=0.0` | natural no-jump |
| Control C2 | each task | `*_ctrl_shuffle` | 101–103 | 9 | `shuffle_targets=true` | no learnable structure |
| S3 | grokking | `grokking_s3_2L64` | 201–203 | 3 | `n_layers=2`, `n_embd=64`, `train_steps=20000`, `dense_until=20000` | architecture match |
| S4 | induction | `induction_s4_lr1e3` | 201–203 | 3 | `learning_rate=0.001` | learning-rate robustness |
| S4 | ICL | `icl_s4_lr3e4` | 201–203 | 3 | `learning_rate=0.0003`, `train_steps=8000`, `eval_interval=20`, `dense_every=20`, `dense_until=8000` | learning-rate robustness |

Sources: each run's config.json, compared with configs/*_v1.json (the counts are from the listing of runs/); logs/run_results.md; logs/confirmation_results.md §2; logs/stress_results.md §1–2. The runs/ directory holds 64 run directories (10 + 15 + 15 + 15 + 9).

All 15 controls ran to completion and all are valid, since no control metric ever reached 0.5. The maxima were 0.019 for induction C2, 0.111–0.166 for ICL and 0.013 for grokking (logs/confirmation_results.md §2). All 9 stress runs completed and all jumped (logs/stress_results.md §0). The longer step counts and the 20-step interval of the S3 and S4-ICL runs are not mentioned in the pre-registration or the activity log. They are visible only in config.json, and the stress report notes the effect of the ICL interval on the minimum lead (logs/stress_results.md §6 item 3).

---

## 7. Results

This section reports observations only. Section 8 interprets them.

### 7.1 Jump times

| Task | Batch 1 t50 per seed | Batch 1 mean t50 | Batch 2 t50 per seed | Batch 1 rise (t90 − t50) | Batch 2 rise |
|---|---|---|---|---|---|
| Induction | 290, 310, 280, 290, 310 | 296 | 330, 290, 330, 270, 300 | 30 each | 20, 30, 30, 30, 30 |
| ICL | 820, 760, 1000, 810, 690 | 816 | 660, 730, 800, 790, 800 | 90, 60, 100, 80, 90 | 110, 80, 90, 90, 70 |
| Grokking | 9300, 5400, 8700, 6700 | 7525 | 11700, 11100, 10700, 9500, 13700 | 5500, 1200, 1200, 1100 | 0, 2600, 1300, 1500, — |

Sources: logs/run_results.md for batch 1, and logs/confirmation_results.md §3.1 for batch 2. The batch-2 rise values are read from the per-run rows.

Every induction and ICL run ends at accuracy 1.0, and the induction and ICL transitions are sharp, with rises of 20–110 steps (logs/run_results.md; logs/confirmation_results.md). Grokking is slower and more variable. In batch 1, the first-crossing and stays-above definitions disagree for seed 1 (t90 12,600 vs 14,800, because of one dip at step 14,700) and for seed 3 (t50 8,200 vs 8,700) (logs/run_results.md). Grokking batch-2 seed 10 has t50 = 13,700 in a 15,000-step run and never stays above 0.9. Its validation accuracy at the last step is 0.895 (metrics.csv of grokking seed 10). Every batch-2 grokking t50 (minimum 9,500) is later than every batch-1 grokking t50 (maximum 9,300) (logs/run_results.md; logs/confirmation_results.md §3.1). Stress-run jump times are in Section 7.7.

### 7.2 Per-task precursor results, batch 1

| Signal | Induction | ICL | Grokking |
|---|---|---|---|
| Total weight norm | **yes** + (5/5, 0.655) | no (1/5) | no (0/4) |
| Effective rank | no (1/5) | no (0/5) | no (0/4) |
| Participation ratio | **yes** − (4/5, 0.166) | no (1/5) | **yes** + (3/4, 0.690) |
| 1 − CKA (representation change) | **yes** + (5/5, 0.310) | **yes** + (4/5, 0.057) | **yes** + (4/4, 0.633) |
| Mean attention entropy | **yes** − (5/5, 0.677) | **yes** − (5/5, 0.159) | **yes** + (3/4, 0.574) |
| Max previous-token score | no (4/5, mixed direction) | **yes** + (5/5, 0.395) | no (2/4) |

Cell format: precursor (direction; qualifying seeds/seeds, median normalised lead). Source: logs/precursor_results.md §3.

No signal met the shared-candidate rule in batch 1 (logs/precursor_results.md §4). Representation change was a precursor in all three tasks with the same direction (+), but the ratio of its largest to smallest median normalised lead was 11.1, above the limit of 3. Attention entropy was a precursor in all three tasks, but it fell in induction and ICL and rose in grokking (lead ratio 4.25) (logs/precursor_results.md §4). Participation ratio was a precursor in exactly two tasks, which triggered the S2 extra-seed rule. Previous-token score in grokking failed by one seed (logs/precursor_results.md §4). Thirteen signal-runs had onsets pinned at the first checkpoint after the reference window (window-limited) (logs/precursor_results.md §9). The descriptive Spearman correlations between onset and t50 range from −1.0 to 1.0 with n ≤ 5 and are not interpreted (logs/precursor_results.md §6).

![Batch-1 signals around t50, induction](../logs/figures/precursor_induction.png)
![Batch-1 signals around t50, ICL](../logs/figures/precursor_icl.png)
![Batch-1 signals around t50, grokking](../logs/figures/precursor_grokking.png)

In each panel, x = (step − t50)/t50, y = smoothed signal − m, and dots mark onsets (logs/precursor_results.md §7).

### 7.3 Replication, batch 2

In batch 2 there were 5 of 6 precursors in induction, 3 of 6 in ICL and 2 of 6 in grokking (logs/confirmation_results.md §0).

| Signal | Induction B1 / B2 | ICL B1 / B2 | Grokking B1 / B2 |
|---|---|---|---|
| Total weight norm | yes / yes → **confirmed** | no / yes | no / no |
| Effective rank | no / no | no / no | no / no |
| Participation ratio | yes / yes → **confirmed** | no / no | yes / no (3/5, one seed short) |
| 1 − CKA | yes / yes → **confirmed** | yes / no (1/5) | yes / yes → **confirmed** |
| Mean attention entropy | yes / yes → **confirmed** | yes / yes → **confirmed** | yes / yes → **confirmed** |
| Max previous-token score | no / yes | yes / yes → **confirmed** | no / no |

Source: logs/confirmation_results.md §4.

Eight of the 18 cells are confirmed. In every confirmed cell the direction is the same in both batches (logs/confirmation_results.md §4). Four cells are precursors in one batch only (logs/confirmation_results.md §11). For attention entropy, the batch-2 median normalised leads are 0.667 for induction, 0.409 for ICL and 0.402 for grokking (logs/confirmation_results.md §3.2). In batch 2, 4 of the 5 qualifying induction seeds for entropy, and 4 of the 5 qualifying grokking seeds for 1 − CKA, are window-limited (logs/confirmation_results.md §3.2). The batch-2 positive control qualified in 10 of 10 runs (logs/confirmation_results.md §3.4).

![Confirmation: batch 1 (blue), batch 2 (orange), controls (gray), induction](../logs/figures/confirmation_induction.png)
![Confirmation, ICL](../logs/figures/confirmation_icl.png)
![Confirmation, grokking](../logs/figures/confirmation_grokking.png)

### 7.4 Controls and specificity

| Signal × task (confirmed cells only) | Counting control onsets | Final status |
|---|---|---|
| Weight norm × induction | C2 3/3 | confirmed, **non-specific** |
| Participation ratio × induction | C2 3/3 | confirmed, **non-specific** |
| 1 − CKA × induction | C2 3/3 | confirmed, **non-specific** |
| 1 − CKA × grokking | C1 0/3, C2 3/3 | confirmed, **non-specific** |
| Attention entropy × induction | C2 2/3 | confirmed, **non-specific** |
| Attention entropy × ICL | C1 0/3, C2 0/3 | **confirmed and specific** |
| Attention entropy × grokking | C1 1/3, C2 0/3 | **confirmed and specific** |
| Previous-token score × ICL | C1 2/3, C2 0/3 | confirmed, **non-specific** |

Sources: logs/confirmation_results.md §5.1 and §6.

In the shuffled-target induction control, five of the six candidate signals had counting onsets in at least 2 of 3 seeds. The exception was effective rank (logs/confirmation_results.md §5.1). For several induction control runs, the onsets fell at the first checkpoint after the reference window, the same pinning seen in the jump runs (logs/confirmation_results.md §11).

### 7.5 Cross-task test and outcome under the decision rules

No signal is confirmed and specific in all three tasks, so there is no shared precursor (logs/confirmation_results.md §7). The labels whose conditions are literally met are as follows (logs/confirmation_results.md §8):

- **Supports:** not met.
- **Partial:** met under both readings. Under reading A (confirmed and specific), the qualifying signal is attention entropy in ICL and grokking, with opposite directions in the two tasks. Under reading B (confirmed only), it is 1 − CKA in induction and grokking. These are different signals.
- **Refutes:** not met, because some signal qualifies in two tasks and not every confirmed cell is non-specific.
- **Inconclusive:** met. A signal fails by one seed (batch 1: previous-token score in grokking; batch 2: participation ratio in grokking), and per-task verdicts flip across the S1 grid. No control reached 0.5.

The pre-registration does not rank Partial against Inconclusive. Deviation 8, written after these results were seen, makes Partial the headline and reports the Inconclusive triggers as limitations (docs/hypothesis.md). The confirmation report itself does not choose (logs/confirmation_results.md §8). Inconclusive "triggers the extra-seed rule", but the extra seeds had already been run as batch 2, and the pre-registration does not say what follows after that (logs/confirmation_results.md §8 (v)).

### 7.6 Sensitivity grid (S1)

| | Batch 1 | Batch 2 |
|---|---|---|
| Runs | induction 5, ICL 5, grokking 4 | induction 5, ICL 5, grokking 5 |
| Cells whose verdict changes in ≥ 1 of 9 variants | 4 of 18 | 5 of 18 |
| Shared candidate in any variant | none | none |
| Most-changed cell | 1 − CKA × ICL (5 of 9 variants) | participation ratio × grokking (5 of 9) |
| Attention entropy, any task | 0 changes | 0 changes |

Sources: logs/sensitivity_results.md and logs/sensitivity_batch2.md, "Summary" and "Number of variants" tables.

Attention entropy is the most stable signal across the grid: it is a precursor in all three tasks in every variant of both batches, with the same split direction (logs/sensitivity_results.md; logs/sensitivity_batch2.md). Its batch-2 lead ratio falls between 1.33 and 5.28 depending on the variant, and the direction rule still excludes it (logs/sensitivity_batch2.md). The grid was not run on the controls or the stress runs, so specificity is "pending" in every variant (logs/sensitivity_results.md, Notes).

A drift diagnostic in the sensitivity reports re-examines the window-limited onsets. When the reference window was moved later (10–40%), the onset was again pinned at the new edge in 8 of 13 batch-1 signal-runs and in 10 of 13 batch-2 signal-runs (logs/sensitivity_results.md; logs/sensitivity_batch2.md, "Counts by pattern").

### 7.7 Stress tests S3 and S4

| Experiment | t50 per seed | Precursors, reading A (≥ 2 of 3) | Precursors, reading B (3 of 3) |
|---|---|---|---|
| S3 grokking, 2 layers × 64 | 9900, 4500, 4600 | 1 − CKA (+), previous-token score (−) | same two |
| S4 induction, lr 0.001 | 110, 100, 110 | weight norm (+), participation ratio (−), 1 − CKA (+), entropy (−), previous-token score (−) | weight norm, 1 − CKA, entropy |
| S4 ICL, lr 0.0003 | 2120, 2360, 2420 | participation ratio (−), entropy (−), previous-token score (+) | entropy, previous-token score |

Source: logs/stress_results.md §0, §3.1 and §4.

Compared with the main configurations, 22 of 36 status comparisons are the same, 6 differ, and 8 cannot be compared because the main configuration is a precursor in one batch only (logs/stress_results.md §0, §5). The difference that matters most is that **attention entropy is not a precursor in S3 grokking**: 0 of 3 seeds qualify, compared with confirmed in main grokking (logs/stress_results.md §4, §5). Previous-token score becomes a precursor in S3 grokking, two of its three onsets are window-limited, and it is not a precursor in main grokking (logs/stress_results.md §3.2, §5). Entropy remains a precursor with the same direction in S4 ICL (logs/stress_results.md §5). In S4 induction the jump comes so early that the reference window holds 3 checkpoints, and most onsets are window-limited (logs/stress_results.md §8). Specificity was not assessed for any stress configuration (logs/stress_results.md §0).

![S3 grokking, 2 layers, width 64](../logs/figures/stress_grokking_s3_2L64.png)
![S4 induction, lr 0.001](../logs/figures/stress_induction_s4_lr1e3.png)
![S4 ICL, lr 0.0003](../logs/figures/stress_icl_s4_lr3e4.png)

### 7.8 Positive control

`attn_max_pattern` qualified, with positive direction, in 10 of 10 batch-1 runs, 10 of 10 batch-2 runs and 6 of 6 S4 runs (logs/precursor_results.md §5; logs/confirmation_results.md §3.4; logs/stress_results.md §4). In batch 1 its normalised leads were 0.607–0.655 in induction and 0.098–0.250 in ICL (logs/precursor_results.md §5). Two batch-2 induction runs and all three S4 induction runs are window-limited for this signal (logs/confirmation_results.md §3.4; logs/stress_results.md §3.2). The positive control was not drawn in any figure (logs/paper_figures_report.md).

---

## 8. Interpretation and limitations

**What the results show.** Within this signal list, these three tasks and this model size, there is no shared precursor in the pre-registered sense. The two-task "Partial" results do not point to one mechanism. Under reading A, the qualifying signal is attention entropy, which moves in opposite directions in ICL and grokking. Under reading B, it is representation change (1 − CKA), which is non-specific in both tasks where it is confirmed (Section 7.5). I therefore regard the main result as negative, with one fragile observation: mean attention entropy changes well before the jump in ICL and in main-configuration grokking, and in neither task do the controls reproduce the change.

**What they do not show.** The fact that entropy falls in ICL and induction and rises in grokking does not mean the two are unrelated. A direction-agnostic version of the signal would treat them as one, but it was not pre-registered. Under deviation 9 it could only ever be exploratory, and it cannot change the label (docs/hypothesis.md). Nothing here shows that any signal causes a jump. A precursor in this project is a temporal lead measured on fixed probe inputs, nothing more.

**Generic drift.** Most of the candidates that look like precursors in induction also have "onsets" in shuffled-target runs that never learn anything (Section 7.4). My reading, which the activity log shares (logs/activity_log.md), is that these signals track ordinary training dynamics, such as weight-norm growth and representation change, and not the emergence of the capability.

**Window-limited onsets.** Many leads sit near 0.7 of t50, which is the largest lead the rule can return: the onset search starts at 30% of t50. The drift diagnostic shows that most pinned onsets move with the window edge (Section 7.6). These signals were already outside the band when the search began, and their "lead" measures the window, not a discrete event. In S4 induction, the reference window holds only 3 checkpoints, so the band itself is poorly estimated (logs/stress_results.md §8). The centred smoothing also lets each smoothed value see two checkpoints ahead, and only the minimum-lead rule of 2 intervals guards against this (logs/precursor_results.md §8).

**Few seeds.** With 4–5 seeds per batch, the "all but one" rule changes verdict on a single run. Four cells flip between batches, and 4–5 of 18 cells flip within the S1 grid (Sections 7.3, 7.6). The stress tests have 3 seeds, and their precursor threshold is ambiguous (Section 5.8). The Spearman correlations are uninformative at this n.

**Small models and synthetic tasks.** The models have 106k–228k parameters (Section 2) and the tasks are synthetic. The fresh-mapping ICL task is essentially an induction lookup, so agreement between induction and ICL is weak evidence for a shared mechanism (docs/hypothesis.md).

**Architecture dependence.** Entropy was a confirmed and specific precursor in grokking with the 1-layer, width-128 model, but not with the 2-layer, width-64 model (Section 7.7). Under deviation 10 this is a limitation of the entropy claim. It suggests that the grokking half of the reading-A result may depend on the architecture.

**Specificity is partial.** Specificity was not assessed for any stress configuration, and induction has only a shuffled-target control (Sections 5.6, 7.7). The controls are anchored at the batch-1 mean t50 (grokking 7,500), but every batch-2 grokking jump came later, between 9,500 and 13,700 (Section 7.1). For batch 2, the control comparison therefore tests a different part of training than the one in which the batch-2 grokking jumps happened.

**Unexplained observations.** (1) Every batch-2 grokking t50 is later than every batch-1 t50, and one batch-2 run (seed 10) does not reach 0.9 by step 15,000 (Section 7.1). All `grokking_main` configurations are identical apart from the seed (logs/run_results.md settings table; my comparison of config.json for seeds 6–10), and the seed also changes the train/validation split (README.md). The activity log says "I'm checking why" (logs/activity_log.md), and no later entry resolves it. **This is unresolved.** (2) The positive control leads accuracy by about 0.6 of t50 in induction, often window-limited. This is earlier than I would expect if the induction score and accuracy rose together, and I have not examined why. (3) The grokking training spikes noted in the first runs were never analysed, although "grokking spike events" was listed as exploratory (docs/hypothesis.md).

**Reproducibility.** Bit-exact determinism has not been checked (Section 4.2, item 7). The reports were produced under two Python and NumPy versions (Section 4.2, item 11).

---

## 9. Status and next steps

**Done.** All pre-registered runs and analyses: main batch 1, confirmation batch 2, 15 controls, S1 on both batches, S3 and S4. After these, I made four paper figures with `checkpoints_analysis/paper_figures.py`. Figure 1 shows the behavioural jumps, figure 2 attention entropy against the controls, figure 3 the signal × task status matrix with S3/S4 disagreements marked, and figure 4 the S1 sensitivity counts. They are saved in `paper/figures/` with a source report in logs/paper_figures_report.md (logs/activity_log.md).

**Plan in the logs.** The activity log's last forward-looking line is "Running the architecture and learning-rate stress tests next" (logs/activity_log.md), and that has been done. The log contains no write-up plan. The steps below are therefore my proposal, not a recorded plan.

1. Investigate the batch-2 grokking delay before writing anything that compares the batches. Because the seed also sets the train/validation split, the split is one candidate explanation, but I have not tested it. Record the result in the activity log.
2. Write up the result as pre-registered: no shared precursor, Partial or Inconclusive with the ambiguities stated, the entropy result with its S3 failure, and the evidence of generic drift.
3. *Optional, exploratory, not able to change the outcome (deviation 9):* a direction-agnostic entropy-change signal, per-head entropy to see which heads drive the grokking increase, and the grokking spike events. Each would be labelled exploratory in any report.

---

## 10. Reproduction

**Repository layout** (README.md; directory listing):

- `transformer_model.py`, `train_transformer.py`, `train_transformer_helpers.py`, `transformer_helper.py`, `seed_utils.py`, `config_utils.py`, `tracking.py`: the model, trainer, settings, checkpoint I/O, seeding, configuration handling and W&B wrapper (repository root).
- `tasks/`: the three synthetic task generators.
- `experiments/`: entry points that train one task and then compute signals for every checkpoint.
- `checkpoints_analysis/`: signal computation (`analyze.py`, `attention_stats.py`, `representation_stats.py`) and the report scripts.
- `configs/`: the locked per-task JSON configurations (do not edit).
- `docs/`: the pre-registration (`hypothesis.md`) and this overview.
- `logs/`: the activity log, all generated reports, and `figures/`.
- `paper/figures/`: paper figures.
- `runs/`: full run directories including checkpoints (excluded from the repository because of size).
- `results_archive/`: archived copy of `config.json`, `metrics.csv` and `signals.csv` for 63 runs, without checkpoints.
- `tests/`: unit tests for the model, tasks and tracking.

**Train a run and compute its signals** (README.md; CLAUDE.md). Run from the repository root:

```bash
python -m experiments.run_induction -O seed=1          # trains, then writes signals.csv
python -m experiments.run_grokking  -O seed=1
python -m experiments.run_icl       -O seed=1
python -m experiments.run_grokking  --skip-analysis    # train only
python -m checkpoints_analysis.analyze runs/<run_dir>  # signals for an existing run
```

Control and stress runs use overrides, for example `-O experiment_name=grokking_ctrl_wd0 -O training.weight_decay=0 -O seed=101` (the override keys are those listed in Section 6, as recorded in each run's config.json). The exact command lines used were not logged.

**Regenerate each report** (module docstrings in checkpoints_analysis/):

```bash
python -m checkpoints_analysis.jump_detection          # logs/run_results.md
python -m checkpoints_analysis.precursor_analysis      # logs/precursor_results.md, logs/figures/precursor_*.png
python -m checkpoints_analysis.sensitivity             # logs/sensitivity_results.md
python -m checkpoints_analysis.sensitivity --seeds 6,7,8,9,10 --out logs/sensitivity_batch2.md
python -m checkpoints_analysis.confirmation_analysis   # logs/confirmation_results.md, logs/figures/confirmation_*.png
python -m checkpoints_analysis.stress_analysis         # logs/stress_results.md, logs/figures/stress_*.png
python -m checkpoints_analysis.paper_figures           # paper/figures/*, logs/paper_figures_report.md
```

The last two were run with `py -3.13` because matplotlib does not import under Python 3.14 on this machine (logs/activity_log.md). Re-running a report script overwrites its report.

**Raw results.** Each run's `config.json`, `metrics.csv` (behaviour at every evaluation), `checkpoints/ckpt_step_XXXXXXX.pt` and `signals.csv` (behaviour and all signals per checkpoint) are in `runs/<timestamp>-<experiment_name>/`, which is excluded from the repository (.gitignore). The archived copy without checkpoints is in `results_archive/`. The same data were also logged to the W&B project `precursor-emergence` (configs/*_v1.json), but W&B is not the reference copy (CLAUDE.md).
