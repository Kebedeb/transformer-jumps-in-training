# Looking for a shared precursor to training jumps


Every number here comes from a file in the repo. Sections 1 to 8 end with a line saying which files.

---

## 1. The short version

**The question.** Induction-head formation, grokking and in-context learning (ICL: answering from examples in the prompt instead of from what's stored in the weights) all show up in training as a sudden jump in accuracy. I wanted to know whether one measurable internal quantity starts changing before the jump in all three, and changes in the same direction.

**What I did.** I trained `TinyTransformerLM` from scratch on three synthetic tasks, one per phenomenon, and saved a checkpoint every 10 steps (induction, ICL) or every 100 steps (grokking). Before looking at any internal signal, I wrote down and committed a pre-registration. It fixed six candidate signals, a rule for what counts as an onset, a rule for what counts as a precursor, a rule for what counts as shared across tasks, control runs that never jump, and a set of stress tests. Then I ran a first batch of seeds, a second batch of new seeds to confirm it, 15 control runs, a sensitivity grid over the analysis parameters, and two stress tests: a different architecture for grokking, and different learning rates for induction and ICL.

**What I found.** No signal met the pre-registered definition of a shared precursor. That held in both batches and in every variant of the sensitivity grid. Eight of the 18 signal-by-task cells were precursors in both batches, but only two of those survived the controls: mean attention entropy in ICL and in grokking. Entropy falls before the jump in ICL and rises before it in grokking, so even that pair doesn't move together. Most of the signals that looked like precursors in induction also "led" in shuffled-target runs that never learn anything, so I read them as ordinary training drift. In the grokking stress test (2 layers, width 64), entropy was no longer a precursor, which weakens the one result that survived. The positive control worked in all 26 runs where it's defined.

Under the literal decision rules, both "Partial" and "Inconclusive" apply, and the pre-registration doesn't say which wins. I later added a clarification, written after seeing the results and marked post hoc, that makes Partial the headline and lists the Inconclusive triggers as limitations.

**Where things stand.** All pre-registered analyses are done, and I've made four paper figures. One thing is unexplained: every grokking run in the second batch jumped later than every run in the first batch.

**Next.** Work out the batch-2 grokking delay, write up the result, and, only as clearly labelled exploratory work, look at why entropy behaves differently in grokking (section 10).

*Where this comes from: `docs/hypothesis.md`, `logs/confirmation_results.md`, `logs/stress_results.md`, `logs/sensitivity_results.md`, `logs/sensitivity_batch2.md`, `logs/precursor_results.md`.*

---

## 2. The question and the hypothesis

A precursor, in this project, is a number computed from a checkpoint (a weight norm, an attention statistic) that leaves its early-training range at a definite step, stays out of that range until the behavioural jump, and does so early enough for the checkpoint spacing to resolve it. The claim is only about timing: the signal moves first. It says nothing about whether the signal causes the jump.

The hypothesis I pre-registered was: do induction-head formation, grokking and ICL emergence share a common internal precursor, a measurable signal that changes before the accuracy jump, in the same direction, in all three tasks? The document fixes the main metric for each task, the jump time, six candidate signals, one positive-control signal, the onset rule, the decision rules, the controls and four stress tests (S1 to S4). Section 6 describes each.

I committed it after the batch-1 accuracy curves and the jump table existed, and before any internal signal was computed. Two records back this up. The 14 batch-1 `signals.csv` files were all written after the commit, and the activity log says the next step was to "compute the signals for the 14 runs." Later changes are listed under "Deviations and clarifications" (section 6.8).

*Where this comes from: `docs/hypothesis.md`, `logs/activity_log.md`.*

---

## 3. The model

`TinyTransformerLM` is the decoder-only transformer from the course repository, with the tokenizer pipeline removed. I changed it so it can return per-head attention weights and the residual stream on request, and so the loss skips unsupervised positions.

- A learned token embedding plus a learned absolute positional embedding. No sinusoidal or rotary encodings.
- `n_layers` pre-LN blocks. Pre-LN means the LayerNorm is applied to the input of each sublayer: x ← x + Attn(LN(x)), then x ← x + MLP(LN(x)). Attention is `nn.MultiheadAttention` with a causal mask. The MLP is Linear → ReLU → Linear, with hidden width `mlp_multiplier × n_embd`.
- A final LayerNorm, then an untied linear unembedding with bias.
- No dropout. The loss is cross-entropy with `ignore_index = -100`.

The "final residual" `resid{L}` that several signals use is the output of the last block, before the final LayerNorm.

I computed the parameter counts by building the model from each configuration and summing `numel()` over all parameters. The trainer prints the same number at the start of every run.

| Configuration (used in) | Layers | Heads | Width | MLP hidden | Context | Vocab | Parameters |
|---|---|---|---|---|---|---|---|
| Induction (main, controls, S4) | 2 | 4 | 64 | 256 | 31 | 64 | 110,336 |
| ICL (main, controls, S4) | 2 | 4 | 64 | 256 | 17 | 40 | 106,344 |
| Grokking (main, controls) | 1 | 4 | 128 | 512 | 3 | 114 | 228,210 |
| Grokking S3 (2 layers, width 64) | 2 | 4 | 64 | 256 | 3 | 114 | 114,994 |

The main grokking model has a different shape from the other two. The pre-registration lists that as a known limitation, and stress test S3 exists to address it.

*Where this comes from: `transformer_model.py`, `configs/*_v1.json`, the S3 runs' `config.json`, `tasks/*.py`.*

---

## 4. The tasks and the data

All three tasks use one convention: `y[b, t]` is the target for the prediction made at position `t`, already shifted by the task, and `y = -100` means "not supervised." Data are generated on the fly, so there are no data files.

Batches come from a `torch.Generator` seeded with the run seed, separate from the one that initialises the model. Each task builds its fixed evaluation sets from a second generator seeded with `seed + 1`. That means changing the seed also changes the held-out set, the grokking train/validation split and the ICL fixed mapping. Accuracy is the mean over supervised positions only. Internal signals are computed on a fixed probe batch, the first 256 sequences of an evaluation set.

### 4.1 Induction

A sequence of 16 distinct tokens from a vocabulary of 64 is shown twice. The input is the 32-token sequence minus its last token (context length 31). The first 16 targets are masked, so 15 positions in the second copy are supervised. For example:

`41 7 59 12 30 3 22 48 15 60 9 35 27 52 18 1 | 41 7 59 12 30 3 22 48 15 60 9 35 27 52 18` → `1`

Each step samples 64 fresh sequences. The held-out metric is `heldout_acc` on 512 fixed sequences. I picked this task because the second copy can only be predicted by looking up what followed the same token the first time, which is the standard setting for induction heads.

### 4.2 Grokking

The input is `[a, b, =]` with a and b in 0 to 112 and `=` as token 113, so the vocabulary is 114 and the context is 3. Only the last position is supervised, with (a + b) mod 113. For example, `17 95 =` → `112`.

All 113² = 12,769 pairs are shuffled once per seed. The first 30% (3,830 pairs) are training data and the rest (8,939) are validation. The configured batch size of 100,000 is larger than the training set, so every step is full-batch. The held-out metric is `val_acc`. I chose modular addition with a small training fraction and strong weight decay because that combination gives the classic delayed generalisation, where training accuracy saturates long before validation accuracy.

### 4.3 In-context learning

Each sequence has 8 (item, label) pairs followed by a query item. There are 32 items (tokens 0 to 31) and 8 labels (tokens 32 to 39), so the vocabulary is 40 and the context is 17. Context items are drawn with replacement, and the query is one of them. Only the last position is supervised, with the query's label. For example:

`5 35 | 19 32 | 5 35 | 2 38 | 27 35 | 11 39 | 19 32 | 30 33 | 19` → `32`

With probability `icl_fraction = 0.5` a sequence uses a fresh random item-to-label mapping that can only be read from the context. Otherwise it uses one fixed mapping per seed, which the weights can memorise. Each step samples 64 sequences. The held-out metric is `fresh_map_acc` on 512 fixed fresh-mapping sequences, and chance is 1/8 = 0.125. A matching `fixed_map` set measures the in-weights part.

One caveat I noted at the time: the fresh-mapping version is essentially the same lookup as induction. So agreement between induction and ICL tells us less than agreement with grokking would.

*Where this comes from: `tasks/*.py`, `configs/*_v1.json`, `train_transformer.py`, `seed_utils.py`, `checkpoints_analysis/analyze.py`, `logs/activity_log.md`, `logs/run_results.md`.*

---

## 5. Training setup, and what I changed along the way

### 5.1 The locked configuration

The optimiser is AdamW over all parameters, with linear learning-rate warmup when `warmup_steps > 0` and gradient clipping when `grad_clip > 0`.

| Setting | Induction | ICL | Grokking |
|---|---|---|---|
| Learning rate | 0.0003 | 0.001 | 0.001 |
| Training steps | 2000 | 3000 | 15000 |
| Batch size | 64 | 64 | 100000 (full batch of 3,830) |
| Warmup steps | 0 | 0 | 100 |
| Weight decay | 0.01 | 0.01 | 1.0 |
| Adam betas | 0.9, 0.999 | 0.9, 0.999 | 0.9, 0.98 |
| Gradient clipping | off | off | off |
| Evaluation interval | 10 | 10 | 100 |
| Checkpoint interval | 10 | 10 | 100 |
| Checkpoints per run | 201 | 301 | 151 |
| Seeds, batch 1 | 1–5 | 1–5 | 1–4 (5 excluded) |
| Seeds, batch 2 | 6–10 | 6–10 | 6–10 |
| Control seeds | 101–103 | 101–103 | 101–103 |
| Stress seeds | 201–203 (S4) | 201–203 (S4) | 201–203 (S3) |

A script compared every `*_main` run's `config.json` against the locked config files and found no differences apart from the seed. I repeated that comparison across all 64 run directories while writing this. Section 7 lists the overrides used for controls and stress runs.

### 5.2 Changes along the way, and why

In order:

1. **Converting the repo.** I started from the course repository and removed the tokenizer and text pipeline. I made the model return attention weights and residuals, made the loss skip -100 positions, fixed a seeding bug in the original, and wrote the three task generators and the checkpoint and signal pipeline.

2. **Moving to W&B.** Training metrics and per-checkpoint signals go to Weights & Biases, grouped by experiment name so seeds overlay. Local `metrics.csv` and `signals.csv` files are kept as the reference copy. W&B's `run.history()` downsamples to about 500 points, so analysis reads either the full history via `scan_history()` or the local CSVs. My first plots used W&B's default x-axis, where one unit is one evaluation instead of one step. I switched every panel to the `step` axis.

3. **Step counts.** At the first settings, induction (10,000 steps, evaluating every 100) hit held-out accuracy 1.0 by about step 200. ICL (10,000 steps) went from a plateau near 0.3 to 1.0 by about step 1000. Grokking (30,000 steps) jumped between about step 9,000 and 11,500 and was flat after about 12,500. So the induction and ICL jumps were covered by only a few measurements, and grokking was running far longer than it needed to. I switched to evaluating and checkpointing every 10 steps in shorter induction and ICL runs, and cut grokking to 15,000 steps. The logs don't say why I landed on exactly 2000 and 3000.

4. **Induction learning rate.** Early induction runs used 0.001. The last exploratory run before locking used 0.0003, and the locked config keeps it. I don't have the reason written down. Stress test S4 later re-ran induction at 0.001, and the jump came at step 100 to 110, with only 3 checkpoints in the reference window. So 0.0003 gives a later, better-resolved jump, but I'm reading that back, not quoting a recorded decision.

5. **Grokking training spikes.** In the first grokking run, training accuracy collapsed several times between about step 700 and 2000 (once to about 0.05), with a smaller dip in both training and validation accuracy near step 12,200. I suspected optimiser instability and tried warmup and gradient clipping. Three runs tested this: a 300-step smoke test with warmup 100; a 15,000-step run with warmup 100 and no clipping, which ended at validation accuracy 1.0; and a 12,000-step run with warmup 100 and clipping at norm 1.0, which had only reached 0.785 by step 12,000. I locked warmup at 100 and left clipping off. I don't have the reason written down. The pre-registration still lists the spikes and the staircase in validation accuracy as known limitations.

6. **Locking the configs.** I then fixed the values in 5.1 and renamed the experiments to `*_main`. The config files are not edited after this, and every later experiment uses command-line overrides.

7. **Determinism.** The code seeds Python, NumPy and PyTorch (including CUDA) and uses a separate seeded generator for batches. I didn't record any determinism check. The code doesn't call `torch.use_deterministic_algorithms` and the device is `"auto"`, so bit-exact reproduction hasn't been demonstrated.

8. **Incomplete grokking seed 5.** The run stopped near step 4,500 when the disk filled. It has no `metrics.csv`, only 46 of the expected 151 checkpoints, and a zero-byte file at step 4,500. I renamed it with an `_INCOMPLETE` suffix and excluded it before the pre-registration, which freezes the data at 14 runs. The jump-detection script still lists it so the exclusion is visible. I didn't re-run it. Batch 2 has five grokking seeds.

9. **Jump detection and "t10."** The first version of `jump_detection.py` reported t10, t50, t90 and the width t90 − t10. ICL accuracy is already at or above 0.1 at step 10, because chance is 0.125, so t10 and the width mean nothing for ICL. I dropped them and used the rise time, t90 − t50, as the sharpness measure for all three tasks. I also added first-crossing versions of every threshold as a check. The two definitions agree for every induction and ICL seed and differ only for grokking seeds 1 and 3.

10. **Shuffled-target option.** After the jump table and the pre-registration, I added `training.shuffle_targets` to the trainer (targets permuted across the batch at every step) for control C2. That went in before the controls and the confirmation batch.

11. **Python versions.** Matplotlib wouldn't import under my default Python 3.14 because a package file had been overwritten by an unrelated script. The stress analysis and paper figures were run under Python 3.13.4 and NumPy 2.3.4. The main and confirmation analyses used Python 3.14.3 and NumPy 2.5.5. Re-running the sensitivity script reproduced `logs/sensitivity_results.md` apart from the version-control lines.

*Where this comes from: `configs/*_v1.json`, `train_transformer.py`, `tracking.py`, `logs/activity_log.md`, `logs/run_results.md`, `docs/hypothesis.md`, each run's `config.json`.*

---

## 6. How I analysed the runs

All of this was fixed in `docs/hypothesis.md` before I looked at any signal, except where I say otherwise. The code is `checkpoints_analysis/precursor_analysis.py`, and the confirmation, sensitivity and stress scripts reuse its functions unchanged.

### 6.1 Jump time

The main metric is `heldout_acc` for induction, `fresh_map_acc` for ICL and `val_acc` for grokking. **t50** is the first evaluated step after which the metric stays at or above 0.5 at every later evaluation. t90 is the same with 0.9. As checks I also use the first crossing of 0.5 and the rise time t90 − t50.

### 6.2 The six signals, and a positive control

Each is computed on the fixed probe batch at every checkpoint. L is the number of layers.

1. **Total weight norm:** the L2 norm of all parameters together.
2. **Effective rank** of the final residual: the exponential of the entropy of the normalised singular values of the centred activations.
3. **Participation ratio** of the final residual: (Σλ)² / Σλ² over the eigenvalues of the activation covariance. It's a second count of how many dimensions the representation uses.
4. **Representation change:** one minus the linear CKA (centred kernel alignment, a similarity measure that ignores rotation and scaling) between the final-residual activations at this checkpoint and the previous one, on the same inputs.
5. **Mean attention entropy:** the entropy of each head's attention distribution, averaged over queries, then over all heads in all layers.
6. **Maximum previous-token score:** for each head, the mean attention from position q to position q − 1, then the maximum over heads.

The **positive control**, `attn_max_pattern`, exists only for induction and ICL. It's the maximum over heads of the attention placed on the keys the task's mechanism should use: in induction, the token after the earlier occurrence of the current token (the standard induction score); in ICL, the label that followed the earlier occurrence of the query item. If this score ever lagged accuracy, I'd suspect the detector or the probe.

I also listed per-head values, per-block weight norms, gradient norm and grokking spike events as exploratory, outside the main claim. None of them has been analysed.

### 6.3 Onset

For each signal and run:

1. Smooth with a rolling median over 5 checkpoints.
2. Define a reference window from 5% to 30% of t50. Take its median m and a robust spread σ = 1.4826 × MAD (median absolute deviation), with a small floor.
3. The onset is the earliest checkpoint after the reference window from which the smoothed signal stays outside m ± 3σ until t50.
4. If the signal is inside the band just before t50, there's no onset. The direction is the sign of (signal at t50 − m).

**Lead** = t50 − onset. **Normalised lead** = lead / t50.

Two implementation details the pre-registration doesn't spell out: the rolling median is centred, so each smoothed value uses the next two checkpoints; and "inside the band at t50" is implemented literally, which, given the minimum lead below, gives the same qualification results as "just before t50."

### 6.4 Precursor and shared-precursor rules

A run **qualifies** if the signal has an onset and its lead is at least max(2 × checkpoint interval, 5% of that run's t50). A signal is a **precursor in a task** if it qualifies in all seeds but one (4 of 5, or 3 of 4) and the qualifying seeds agree on direction.

A signal is a **shared precursor** if it's a precursor in all three tasks, specific in all three (section 6.5), goes the same direction in all three, and its median normalised leads across tasks are within a factor of 3 of each other.

The outcome labels:

- **Supports:** at least one shared precursor.
- **Partial:** a signal qualifies in induction and ICL only, or in only two tasks.
- **Refutes** (for this signal list and setup): no signal qualifies in two or more tasks, or every candidate is non-specific.
- **Inconclusive:** a signal fails by one seed, or a control reaches 50% accuracy, or the result flips across the sensitivity grid. This triggers the extra-seed rule.

The pre-registration also asked for the Spearman correlation between onset and t50 across seeds in each task, as a descriptive number.

### 6.5 Controls

Controls are runs that never jump. They test whether a signal's "onset" is tied to the jump or happens anyway during training.

- **C1, natural no-jump:** grokking with weight decay 0, and ICL with `icl_fraction = 0` (fixed mapping only, so the fresh-mapping metric has nothing to learn from). There's no C1 for induction.
- **C2, shuffled targets:** all three tasks, with targets permuted across the batch at every step, so there's nothing to learn.
- Three seeds each (101 to 103), with the same steps and checkpoints as the main runs.

Controls have no t50, so each is anchored at the batch-1 mean t50 (296, 816, 7525), snapped to the nearest checkpoint (300, 820, 7500), and put through the same onset rule. A signal is **non-specific** for a task if it has a counting onset in at least 2 of 3 seeds of either control type.

### 6.6 Confirmation, sensitivity and stress tests

- **S2, confirmation batch.** If the outcome was Inconclusive, or a signal qualified in two of three tasks, seeds 6 to 10 would be run on all three tasks before concluding. Batch 1 triggered this because participation ratio was a precursor in exactly two tasks. I analysed batch 2 on its own with the same rules, and a signal counts as **confirmed** only if it's a precursor in both batches.
- **S1, sensitivity grid.** Re-run the onset analysis with one parameter changed at a time: smoothing window 3 or 9, band 2σ or 5σ, reference window 5–15% or 10–40%, first-crossing t50, minimum lead 2% or 10%. That's 9 variants and no new training.
- **S3, architecture match.** Grokking with 2 layers and width 64, 3 seeds.
- **S4, learning rate.** Induction at 0.001 and ICL at 0.0003, 3 seeds each.

### 6.7 What the rules left unclear

The confirmation report lists five ambiguities and doesn't pick a reading:

1. "Qualifies" in Partial and Refutes could mean confirmed and specific (reading A) or just confirmed (reading B).
2. The labels aren't ranked when more than one applies.
3. "A control reaches 50%" could mean touching 0.5 once or staying above it.
4. It isn't stated which batch or which signals "fails by one seed" and "flips across the grid" refer to.
5. Inconclusive triggers the extra-seed rule, but the extra seeds had already been run.

For the 3-seed stress runs, "all but one" could mean 2 of 3 (reading A) or 3 of 3 (reading B).

### 6.8 Deviations and clarifications

| # | What it says | When I wrote it |
|---|---|---|
| 1 | Seeds 1–5 (1–4 for grokking) are batch 1, seeds 6–10 are batch 2, analysed alone with the same rules. Confirmed = precursor in both. | After batch-1 signals, before any batch-2 or control analysis |
| 2 | Onsets pinned at the first checkpoint after the reference window are marked "window-limited," and their leads are lower bounds. | Same |
| 3 | Exploratory: compare each lead with the rise time t90 − t50. | Same |
| 4 | A control is valid only if its metric never stays at or above 0.5. | Same |
| 5 | Controls anchored at the batch-1 mean t50, snapped to a checkpoint. | Same |
| 6 | Non-specific = counting onset in at least 2 of 3 seeds of either control type. | Same |
| 7 | "Qualifies" in Partial/Refutes is reported under both readings. Both give Partial. | After seeing the confirmation results (post hoc) |
| 8 | If Partial and Inconclusive are both met, Partial is the headline and the Inconclusive triggers are limitations. | After (post hoc) |
| 9 | Any analysis not in the pre-registration is exploratory and can't change the label. | After (post hoc) |
| 10 | S3 and S4 are reported under both 3-seed readings and don't change the label. A claim that fails a stress test is a limitation of that claim. | After (post hoc). The stress report was generated before this text existed. |

Deviations 1 to 6 were written before the confirmation and control report was generated, but after the batch-2 and control signal files had been computed. The activity log says the control rules were fixed "before looking at them," but the records can't independently show the text was written before those files were opened. Deviations 7 to 10 were written after the reports and are marked post hoc.

*Where this comes from: `docs/hypothesis.md`, `checkpoints_analysis/precursor_analysis.py`, `logs/confirmation_results.md`, `logs/stress_results.md`, `logs/activity_log.md`.*

---

## 7. The experiments

| Group | Task | Experiment name | Seeds | Runs | Overrides from locked config | Purpose |
|---|---|---|---|---|---|---|
| Exploratory (before locking) | all three | `*_v1` | 1234 | 10 | various (section 5.2) | find settings that give a clean jump |
| Main, batch 1 | induction / ICL / grokking | `*_main` | 1–5 / 1–5 / 1–4 | 14 analysed (+1 excluded) | none | pre-registered main analysis |
| Main, batch 2 | induction / ICL / grokking | `*_main` | 6–10 each | 15 | none | confirmation (S2) |
| Control C1 | grokking | `grokking_ctrl_wd0` | 101–103 | 3 | `weight_decay=0` | natural no-jump |
| Control C1 | ICL | `icl_ctrl_fixedonly` | 101–103 | 3 | `icl_fraction=0.0` | natural no-jump |
| Control C2 | each task | `*_ctrl_shuffle` | 101–103 | 9 | `shuffle_targets=true` | nothing to learn |
| S3 | grokking | `grokking_s3_2L64` | 201–203 | 3 | `n_layers=2`, `n_embd=64`, `train_steps=20000`, `dense_until=20000` | architecture match |
| S4 | induction | `induction_s4_lr1e3` | 201–203 | 3 | `learning_rate=0.001` | learning-rate check |
| S4 | ICL | `icl_s4_lr3e4` | 201–203 | 3 | `learning_rate=0.0003`, `train_steps=8000`, `eval_interval=20`, `dense_every=20`, `dense_until=8000` | learning-rate check |

The `runs/` folder holds 64 run directories (10 + 15 + 15 + 15 + 9).

All 15 controls finished and all are valid, since no control metric ever reached 0.5. The maximum accuracies were 0.019 for induction C2, 0.111 to 0.166 for ICL, and 0.013 for grokking. All 9 stress runs finished and all jumped. The longer step counts and the 20-step interval in S3 and S4-ICL aren't mentioned in the pre-registration or the activity log. They show up only in `config.json`, and the stress report notes what the 20-step ICL interval does to the minimum lead.

*Where this comes from: each run's `config.json`, `logs/run_results.md`, `logs/confirmation_results.md` (section 2), `logs/stress_results.md` (sections 1 and 2).*

---

## 8. Results

This section only reports what came out. Section 9 is where I interpret it.

### 8.1 Jump times

| Task | Batch 1 t50, per seed | Batch 1 mean | Batch 2 t50, per seed | Batch 1 rise (t90 − t50) | Batch 2 rise |
|---|---|---|---|---|---|
| Induction | 290, 310, 280, 290, 310 | 296 | 330, 290, 330, 270, 300 | 30 each | 20, 30, 30, 30, 30 |
| ICL | 820, 760, 1000, 810, 690 | 816 | 660, 730, 800, 790, 800 | 90, 60, 100, 80, 90 | 110, 80, 90, 90, 70 |
| Grokking | 9300, 5400, 8700, 6700 | 7525 | 11700, 11100, 10700, 9500, 13700 | 5500, 1200, 1200, 1100 | 0, 2600, 1300, 1500, — |

Every induction and ICL run ends at accuracy 1.0, and both transitions are sharp, with rises of 20 to 110 steps. Grokking is slower and more variable. In batch 1, the first-crossing and stays-above definitions disagree for seed 1 (t90 12,600 vs 14,800, because of one dip at step 14,700) and seed 3 (t50 8,200 vs 8,700). In batch 2, seed 10 has t50 = 13,700 in a 15,000-step run and never stays above 0.9; its last validation accuracy is 0.895.

The one odd thing here is that every batch-2 grokking t50 (minimum 9,500) is later than every batch-1 grokking t50 (maximum 9,300).

### 8.2 Precursors in each task, batch 1

| Signal | Induction | ICL | Grokking |
|---|---|---|---|
| Total weight norm | **yes** + (5/5, 0.655) | no (1/5) | no (0/4) |
| Effective rank | no (1/5) | no (0/5) | no (0/4) |
| Participation ratio | **yes** − (4/5, 0.166) | no (1/5) | **yes** + (3/4, 0.690) |
| Representation change (1 − CKA) | **yes** + (5/5, 0.310) | **yes** + (4/5, 0.057) | **yes** + (4/4, 0.633) |
| Mean attention entropy | **yes** − (5/5, 0.677) | **yes** − (5/5, 0.159) | **yes** + (3/4, 0.574) |
| Max previous-token score | no (4/5, mixed direction) | **yes** + (5/5, 0.395) | no (2/4) |

Each cell reads: precursor (direction; qualifying seeds / seeds, median normalised lead).

No signal met the shared-candidate rule in batch 1. Representation change was a precursor in all three tasks, in the same direction, but the ratio of its largest to smallest median normalised lead was 11.1, well past the limit of 3. Attention entropy was a precursor in all three, but it fell in induction and ICL and rose in grokking (lead ratio 4.25). Participation ratio was a precursor in exactly two tasks, which triggered the confirmation batch. Previous-token score in grokking missed by one seed. Thirteen signal-runs had onsets pinned at the first checkpoint after the reference window. The Spearman correlations between onset and t50 range from −1.0 to 1.0 with n ≤ 5, and I don't interpret them.

![Batch-1 signals around t50, induction](../logs/figures/precursor_induction.png)
![Batch-1 signals around t50, ICL](../logs/figures/precursor_icl.png)
![Batch-1 signals around t50, grokking](../logs/figures/precursor_grokking.png)

In each panel, x = (step − t50) / t50, y = smoothed signal − m, and dots mark onsets.

### 8.3 Replication in batch 2

Batch 2 had 5 of 6 precursors in induction, 3 of 6 in ICL and 2 of 6 in grokking.

| Signal | Induction (B1 / B2) | ICL (B1 / B2) | Grokking (B1 / B2) |
|---|---|---|---|
| Total weight norm | yes / yes → **confirmed** | no / yes | no / no |
| Effective rank | no / no | no / no | no / no |
| Participation ratio | yes / yes → **confirmed** | no / no | yes / no (3/5, one seed short) |
| Representation change | yes / yes → **confirmed** | yes / no (1/5) | yes / yes → **confirmed** |
| Mean attention entropy | yes / yes → **confirmed** | yes / yes → **confirmed** | yes / yes → **confirmed** |
| Max previous-token score | no / yes | yes / yes → **confirmed** | no / no |

Eight of the 18 cells are confirmed, and in every confirmed cell the direction matches across batches. Four cells are precursors in one batch only. For attention entropy, the batch-2 median normalised leads are 0.667 (induction), 0.409 (ICL) and 0.402 (grokking). In batch 2, four of the five qualifying induction seeds for entropy and four of the five qualifying grokking seeds for representation change are window-limited. The positive control qualified in 10 of 10 batch-2 runs.

![Confirmation: batch 1 (blue), batch 2 (orange), controls (gray), induction](../logs/figures/confirmation_induction.png)
![Confirmation, ICL](../logs/figures/confirmation_icl.png)
![Confirmation, grokking](../logs/figures/confirmation_grokking.png)

### 8.4 Controls and specificity

| Confirmed cell | Counting control onsets | Final status |
|---|---|---|
| Weight norm × induction | C2 3/3 | confirmed, **non-specific** |
| Participation ratio × induction | C2 3/3 | confirmed, **non-specific** |
| Representation change × induction | C2 3/3 | confirmed, **non-specific** |
| Representation change × grokking | C1 0/3, C2 3/3 | confirmed, **non-specific** |
| Attention entropy × induction | C2 2/3 | confirmed, **non-specific** |
| Attention entropy × ICL | C1 0/3, C2 0/3 | **confirmed and specific** |
| Attention entropy × grokking | C1 1/3, C2 0/3 | **confirmed and specific** |
| Previous-token score × ICL | C1 2/3, C2 0/3 | confirmed, **non-specific** |

In the shuffled-target induction control, five of the six candidate signals had counting onsets in at least 2 of 3 seeds. The exception was effective rank. For several induction control runs the onsets sat at the first checkpoint after the reference window, the same pinning seen in the real runs.

### 8.5 Cross-task test and outcome

No signal is confirmed and specific in all three tasks, so there is no shared precursor. The labels whose conditions are literally met:

- **Supports:** not met.
- **Partial:** met under both readings. Under reading A (confirmed and specific), the signal is attention entropy in ICL and grokking, with opposite directions in the two tasks. Under reading B (confirmed only), it's representation change in induction and grokking. These are different signals.
- **Refutes:** not met, because some signal qualifies in two tasks and not every confirmed cell is non-specific.
- **Inconclusive:** met. A signal fails by one seed (batch 1: previous-token score in grokking; batch 2: participation ratio in grokking), and per-task verdicts flip across the sensitivity grid. No control reached 0.5.

The pre-registration doesn't rank Partial against Inconclusive. Deviation 8, written after I saw these results, makes Partial the headline. The confirmation report itself doesn't choose.

### 8.6 Sensitivity grid

| | Batch 1 | Batch 2 |
|---|---|---|
| Runs | induction 5, ICL 5, grokking 4 | induction 5, ICL 5, grokking 5 |
| Cells whose verdict changes in at least 1 of 9 variants | 4 of 18 | 5 of 18 |
| Shared candidate in any variant | none | none |
| Most-changed cell | representation change × ICL (5 of 9) | participation ratio × grokking (5 of 9) |
| Attention entropy, any task | 0 changes | 0 changes |

Attention entropy is the steadiest signal in the grid. It's a precursor in all three tasks in every variant of both batches, always with the split direction. Its batch-2 lead ratio ranges from 1.33 to 5.28 depending on the variant, and the direction rule still rules it out. I ran the grid only on the main runs, not the controls or stress runs, so specificity is still pending in every variant.

The sensitivity reports also re-examine the window-limited onsets. When I moved the reference window later (10 to 40%), the onset was pinned again at the new edge in 8 of 13 batch-1 signal-runs and 10 of 13 batch-2 signal-runs.

### 8.7 Stress tests

| Experiment | t50 per seed | Precursors, reading A (≥ 2 of 3) | Precursors, reading B (3 of 3) |
|---|---|---|---|
| S3 grokking, 2 layers × width 64 | 9900, 4500, 4600 | representation change (+), previous-token score (−) | same two |
| S4 induction, lr 0.001 | 110, 100, 110 | weight norm (+), participation ratio (−), representation change (+), entropy (−), previous-token score (−) | weight norm, representation change, entropy |
| S4 ICL, lr 0.0003 | 2120, 2360, 2420 | participation ratio (−), entropy (−), previous-token score (+) | entropy, previous-token score |

Compared with the main configs, 22 of 36 status comparisons are the same, 6 differ, and 8 can't be compared because the main config is a precursor in only one batch.

The difference that matters most is that attention entropy is not a precursor in S3 grokking: 0 of 3 seeds qualify, compared with confirmed in main grokking. Previous-token score becomes a precursor in S3 grokking (two of its three onsets are window-limited) but isn't one in main grokking. Entropy stays a precursor, in the same direction, in S4 ICL. In S4 induction the jump comes so early that the reference window holds only 3 checkpoints and most onsets are window-limited. I didn't assess specificity for any stress config.

![S3 grokking, 2 layers, width 64](../logs/figures/stress_grokking_s3_2L64.png)
![S4 induction, lr 0.001](../logs/figures/stress_induction_s4_lr1e3.png)
![S4 ICL, lr 0.0003](../logs/figures/stress_icl_s4_lr3e4.png)

### 8.8 Positive control

`attn_max_pattern` qualified, with positive direction, in 10 of 10 batch-1 runs, 10 of 10 batch-2 runs and 6 of 6 S4 runs. In batch 1 its normalised leads were 0.607 to 0.655 in induction and 0.098 to 0.250 in ICL. Two batch-2 induction runs and all three S4 induction runs are window-limited for this signal. I haven't drawn it in any figure.

*Where this comes from: `logs/run_results.md`, `logs/precursor_results.md`, `logs/confirmation_results.md`, `logs/sensitivity_results.md`, `logs/sensitivity_batch2.md`, `logs/stress_results.md`.*

---

## 9. What it means, and what it doesn't

**What the results show.** Within this signal list, these three tasks and this model size, there's no shared precursor in the pre-registered sense. The two-task "Partial" results don't point to one mechanism. Under reading A the signal is attention entropy, which goes opposite ways in ICL and grokking. Under reading B it's representation change, which is non-specific in both tasks where it's confirmed. So I treat the main result as negative, with one fragile observation: mean attention entropy changes well before the jump in ICL and in the main grokking config, and the controls don't reproduce that change in either.

**What they don't show.** Entropy falling in ICL and induction while rising in grokking doesn't mean the two are unrelated. A direction-agnostic version of the signal would treat them as one, but I didn't pre-register one. Under deviation 9 it could only be exploratory and couldn't change the label. Nothing here shows that any signal causes a jump. A precursor in this project is a temporal lead on fixed probe inputs, nothing more.

**Generic drift.** Most of the candidates that look like precursors in induction also have "onsets" in shuffled-target runs that never learn. My reading is that those signals track ordinary training dynamics, like weight-norm growth and representation change, and not the emergence of the capability.

**Window-limited onsets.** Many leads sit near 0.7 of t50, which is the largest lead the rule can return, because the onset search starts at 30% of t50. The drift diagnostic shows most pinned onsets move with the window edge. Those signals were already outside the band when the search began, so their "lead" mostly measures the window, not a discrete event. In S4 induction the reference window holds only 3 checkpoints, so the band itself is poorly estimated. And because the smoothing is centred, each smoothed value sees two checkpoints ahead. Only the minimum-lead rule guards against that.

**Few seeds.** With 4 or 5 seeds per batch, the "all but one" rule can change a verdict on a single run. Four cells flip between batches, and 4 or 5 of 18 cells flip within the sensitivity grid. The stress tests have 3 seeds, and their threshold is ambiguous. The Spearman correlations are uninformative at this n.

**Small models, synthetic tasks.** The models have 106k to 228k parameters. The fresh-mapping ICL task is essentially an induction lookup, so induction and ICL agreeing is weak evidence for a shared mechanism.

**Architecture.** Entropy was a confirmed and specific precursor in grokking with the 1-layer, width-128 model, but not with the 2-layer, width-64 model. Under deviation 10 that's a limitation of the entropy claim, and it suggests the grokking half of the reading-A result may depend on the architecture.

**Specificity is partial.** I didn't assess it for any stress config, and induction has only a shuffled-target control. The controls are anchored at the batch-1 grokking mean (7,500), but every batch-2 grokking jump came later, between 9,500 and 13,700. So for batch 2 the control comparison covers a different stretch of training than the one where the batch-2 jumps happened.

**Things I haven't explained.**

1. Every batch-2 grokking t50 is later than every batch-1 t50, and one batch-2 run (seed 10) doesn't reach 0.9 by step 15,000. The `grokking_main` configs are identical apart from the seed, but the seed also changes the train/validation split. The split is one candidate explanation, and I haven't tested it. This is unresolved.
2. The positive control leads accuracy by about 0.6 of t50 in induction, often window-limited. That's earlier than I'd expect if the induction score and accuracy rose together, and I haven't looked into why.
3. The grokking training spikes were never analysed, even though "grokking spike events" was on the exploratory list.

**Reproducibility.** I haven't checked bit-exact determinism (section 5.2, item 7), and the reports were produced under two Python and NumPy versions (item 11).

---

## 10. Where things stand, and what's next

**Done.** All pre-registered runs and analyses: batch 1, batch 2, the 15 controls, S1 on both batches, S3 and S4. I made four paper figures with `checkpoints_analysis/paper_figures.py`, saved in `paper/figures/` with a source report in `logs/paper_figures_report.md`: the behavioural jumps, attention entropy against the controls, a signal-by-task status matrix with the S3/S4 disagreements marked, and the S1 sensitivity counts.

**Plan.** The activity log has no recorded write-up plan, so this is my proposal:

1. Look into the batch-2 grokking delay before writing anything that compares the batches, and put the answer in the activity log. Because the seed also sets the train/validation split, the split is one candidate explanation.
2. Write up the result as pre-registered: no shared precursor, Partial or Inconclusive with the ambiguities stated, the entropy result with its S3 failure, and the evidence of generic drift.
3. Optionally, as clearly exploratory work that can't change the label: a direction-agnostic entropy-change signal, per-head entropy to see which heads drive the grokking increase, and the grokking spike events. Any report of these would say so.

---

## 11. Reproducing this

**Repo layout:**

- Repo root: `transformer_model.py`, `train_transformer.py`, `train_transformer_helpers.py`, `transformer_helper.py`, `seed_utils.py`, `config_utils.py`, `tracking.py`. These are the model, trainer, settings, checkpoint I/O, seeding, configuration handling and W&B wrapper.
- `tasks/`: the three synthetic task generators.
- `experiments/`: entry points that train one task and then compute signals for every checkpoint.
- `checkpoints_analysis/`: signal computation (`analyze.py`, `attention_stats.py`, `representation_stats.py`) and the report scripts.
- `configs/`: the locked per-task JSON configs. Don't edit them.
- `docs/`: the pre-registration (`hypothesis.md`) and this overview.
- `logs/`: the activity log, all generated reports, and `figures/`.
- `paper/figures/`: paper figures.
- `runs/`: full run directories with checkpoints. Excluded from the repo because of size.
- `results_archive/`: copies of `config.json`, `metrics.csv` and `signals.csv` for 63 runs, without checkpoints.
- `tests/`: unit tests for the model, tasks and tracking.

**Train a run and compute its signals**, from the repo root:

```bash
python -m experiments.run_induction -O seed=1          # trains, then writes signals.csv
python -m experiments.run_grokking  -O seed=1
python -m experiments.run_icl       -O seed=1
python -m experiments.run_grokking  --skip-analysis    # train only
python -m checkpoints_analysis.analyze runs/<run_dir>  # signals for an existing run
```

Controls and stress runs use overrides, for example `-O experiment_name=grokking_ctrl_wd0 -O training.weight_decay=0 -O seed=101`. The override keys are the ones in section 7, with their config section in front (`training.`, `task.`, `model.` or `checkpoints.`), as recorded in each run's `config.json`. I didn't log the exact command lines.

**Regenerate each report:**

```bash
python -m checkpoints_analysis.jump_detection          # logs/run_results.md
python -m checkpoints_analysis.precursor_analysis      # logs/precursor_results.md, logs/figures/precursor_*.png
python -m checkpoints_analysis.sensitivity             # logs/sensitivity_results.md
python -m checkpoints_analysis.sensitivity --seeds 6,7,8,9,10 --out logs/sensitivity_batch2.md
python -m checkpoints_analysis.confirmation_analysis   # logs/confirmation_results.md, logs/figures/confirmation_*.png
python -m checkpoints_analysis.stress_analysis         # logs/stress_results.md, logs/figures/stress_*.png
python -m checkpoints_analysis.paper_figures           # paper/figures/*, logs/paper_figures_report.md
```

The last two were run with `py -3.13` because matplotlib wouldn't import under Python 3.14 on this machine. Re-running a script overwrites its report.

**Raw results.** Each run's `config.json`, `metrics.csv` (behaviour at every evaluation), `checkpoints/ckpt_step_XXXXXXX.pt` and `signals.csv` (behaviour plus every signal per checkpoint) are in `runs/<timestamp>-<experiment_name>/`, which `.gitignore` excludes. The copy without checkpoints is in `results_archive/`. The same data went to the W&B project `precursor-emergence`, but W&B isn't the reference copy.