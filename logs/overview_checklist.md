# Checklist for docs/project_overview.md

Written 2026-12-02 alongside docs/project_overview.md. This file lists everything I could not verify, every conflict between files, every number I could not find in a source file, and every number I derived myself. No training, signal computation or report script was run. Two read-only scripts were used: one compared each run's config.json with configs/*_v1.json, and one instantiated the model to count parameters. No existing file was modified.

## A. Could not verify

1. **Determinism checks.** The request mentions them. No source file records one: not logs/activity_log.md, any report, tests/, or any commit message (I searched for "determin"). The overview says so (Section 4.2 item 7). The code seeds everything and uses a separate batch generator, but it does not call `torch.use_deterministic_algorithms`, and the device is `"auto"`.
2. **Reason for the induction learning rate of 0.0003.** Config.json shows the switch from 0.001 (runs up to 2026-10-20) to 0.0003 (`2026-11-14-234115-induction_v1`, then the configuration locked in commit `553ae69`). No file records why. The overview offers a reading based on the S4 results and labels it as mine.
3. **Warmup and gradient-clipping decision for grokking.** The runs exist: `2026-10-20-152810` (300-step smoke test), `2026-10-20-153753` (warmup 100, 15k steps) and `2026-11-14-222731` (warmup 100 plus clip 1.0, 12k steps, val_acc 0.785 at the end). The locked configuration has warmup 100 and clip 0. No file records the comparison or the reason. I did not check whether warmup removed the training-accuracy collapses, because that would be new analysis. The 2026-10-20 runs already have `warmup_steps` in config.json, but the warmup code was only committed on 2026-11-15 (`23f0d68`), so those runs used uncommitted code.
4. **Exact choice of 2000 and 3000 steps** for induction and ICL. The activity log gives the motivation (shorter runs, finer measurement) but not the specific numbers.
5. **When deviations 1–6 were written.** docs/hypothesis.md dates them 2026-11-17, "before any seed 6-10 run was analysed". They were committed in `3ddded7` on 2026-11-19 00:09. The batch-2 and control signals.csv files were written on 2026-11-18 between 17:48 and 18:25 (file modification times). The batch-1 S1 report (provenance HEAD `07b31ba`) shows docs/hypothesis.md as modified but uncommitted at that time, so its contents then are unknown. Git confirms only that the deviations were committed before logs/confirmation_results.md was generated (HEAD `3ddded7`).
6. **Deviations 7–10** state that they were written after confirmation_results.md. This agrees with git: commit `6ac4748`, and neither the confirmation nor the stress report lists docs/hypothesis.md as modified. That means deviation 10 (about the S3/S4 readings) was also written after logs/stress_results.md was generated.
7. **Disk-full cause of grokking seed 5.** This rests on the experimenter's statement in logs/run_results.md and docs/hypothesis.md. The files show only that the run stopped: 46 checkpoints, a zero-byte checkpoint at step 4500, no metrics.csv.
8. **Command lines for the control and stress runs** were not logged. The overrides are inferred from config.json.
9. **Undocumented overrides in the stress runs.** S3 ran 20,000 steps instead of 15,000. S4 ICL ran 8,000 steps with evaluation and checkpoints every 20. Neither docs/hypothesis.md nor logs/activity_log.md mentions this or gives a reason. Only config.json shows it, and logs/stress_results.md §6 item 3 notes the effect of the ICL interval on the minimum lead.
10. **Control runs used uncommitted code.** The `shuffle_targets` option was committed in `ea9e699` on 2026-11-18, after the C2 control runs (directories dated 2026-11-17).
11. **Figures.** I confirmed that the nine PNG files in logs/figures/ exist and embedded them by relative path. I did not open the images to check what they show. The descriptions come from the reports. The paper figures in paper/figures/ are only mentioned, not embedded, as requested.
12. **Batch-2 grokking delay.** The activity log (Nov 19) says "I'm checking why", and no later entry resolves it. It is reported as unresolved.
13. **Write-up plan.** logs/activity_log.md contains no plan after the stress tests and figures. The next steps in Section 9 of the overview are my proposal and are labelled as such.
14. **Hardware and runtime.** Device is "auto" in every config, and nothing records whether runs used CPU or GPU, or how long they took.

## B. Conflicts between files

1. **Ordering inside logs/activity_log.md.** The "Report from Claude, 2026-11-19" entry (stress analysis done) comes before the "Nov 19, 2026" entry, and the later entry says "Running the architecture and learning-rate stress tests next". The stress runs' config.json timestamps (2026-11-18 22:45 to 2026-11-19 01:29) and logs/stress_results.md show that the stress tests were run. The overview follows the run files and reports.
2. **Control validity rule.** docs/hypothesis.md (Controls) says a control counts only if its metric "never reaches 0.5". Deviation 4 says "never stays at or above 0.5". This has no practical effect, because the highest control metric is 0.166 (logs/confirmation_results.md §2). It is noted in the overview (Section 5.8).
3. **Checkpoint interval.** docs/hypothesis.md gives 10 for ICL. The S4 ICL config.json uses 20. The analysis takes the interval from the spacing in signals.csv, which is closer to the data, and the overview uses 20.
4. **Onset rule wording.** docs/hypothesis.md says "rolling median" and "inside the band just before t50". The implementation uses a centred median and tests "at t50" (logs/precursor_results.md §8 items 5 and 8). The report argues that the two readings give identical qualification results. The overview describes the implementation.
5. **Code defaults.** In train_transformer_helpers.py, the `TrainingSettings` dataclass default is `warmup_steps = 100`, but `load_experiment_settings` defaults to 0, and `OutputSettings` is defined twice. Every locked config sets these keys explicitly, so the main runs are unaffected. Exploratory runs without the key got 0.
6. **README.md is out of date.** Its layout omits docs/, runs/, results_archive/ and paper/. Its configuration table omits `warmup_steps`, `grad_clip` and `shuffle_targets`. Its Status section reads "to be determined". The overview's layout comes from the directory listing.
7. **CLAUDE.md vs this request.** CLAUDE.md asks for an activity-log entry after any notable task. The request forbids modifying any file other than the two deliverables. I followed the request and added no activity-log entry.
8. **logs/precursor_results.md** says "Controls have not been run", which was true when it was generated and was later superseded by logs/confirmation_results.md. This is not a real conflict and needs no change.

## C. Numbers not found in any source file

1. Batch-2 mean t50 per task. No report gives it, and I did not compute it. The overview lists the per-seed values instead.
2. Batch-2 first-crossing t50 values. logs/sensitivity_batch2.md says they were not checked against any reference table.
3. The number or size of training-accuracy collapses in grokking runs with and without warmup.
4. Chance accuracy for grokking (1/113) and the exact chance level for induction. The activity log says only "~0.02". Neither is used as a number in the overview.

## D. Numbers I derived or read directly (not from a report)

These are in the overview with their source given as code or a raw run file:

- Parameter counts 110,336 / 106,344 / 228,210 / 114,994. Computed by instantiating `TinyTransformerLM` (transformer_model.py) with each model block and the task's `vocab_size` and `block_size`, then summing `numel()`. They match logs/activity_log.md (about 110k, 106k and 228k).
- Context lengths 31 / 17 / 3, vocabularies 64 / 40 / 114, MLP hidden widths 256 / 256 / 512, and the grokking split of 3,830 / 8,939 out of 12,769. Computed from tasks/*.py and configs/*_v1.json.
- val_acc 0.895 at step 15000 (`2026-11-17-225030-grokking_main/metrics.csv`), 1.0 at step 15000 (`2026-10-20-153753-grokking_v1/metrics.csv`) and 0.785 at step 12000 (`2026-11-14-222731-grokking_v1/metrics.csv`). Read from the last row of each file.
- 64 run directories in runs/ and 63 in results_archive/. Directory listings.
- File modification times of signals.csv: batch 1 from 2026-11-17 11:02 to 11:23; batch 2 and controls from 2026-11-18 17:48 to 18:25.
- "26 of 26" positive-control runs. The sum 10 + 10 + 6 of counts from logs/precursor_results.md, logs/confirmation_results.md and logs/stress_results.md.
- 22 / 6 / 8 stress comparisons and the S1 counts are taken directly from the reports. They are listed here only because they are aggregates.

## E. Length

The overview runs to roughly 6,500 words of prose plus tables, against a target of about 4,000. The required content (ten sections, a full change history and the deviation table) and the citation after every number account for most of the excess. If it needs to be shorter, the first candidates for cutting are Sections 5.8 and 4.2 items 10–11.
