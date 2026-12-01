# Revision 1b: departures from the analysis plan and implementation choices (B1-B4)

Plan: `docs/ANALYSIS_PLAN_revision1b.md` (commit 2b6e48a, tag `prereg-revision1b`). This file covers analyses B1-B4 only
(`results/revision1b/b1_metadata`, `b2_beyond_timing`, `b2_lodo`, `b2_date_probe`, `b3_ripe_overripe`, `b4_elapsed`).
B5-B7 are reported elsewhere. Items marked **departure** change what the plan says; items marked **choice** fix a detail the
plan left open; items marked **addition** were not in the plan and are reported as supplementary.

## Common

1. **Choice: class weights.** The plan does not specify class weights for the metadata models and for T / T+S. Primary fits are
   unweighted (as written in the plan); every metadata model, T and T+S is also reported with `class_weight='balanced'`
   (rows tagged `[balanced]`). The wording rule is applied to the unweighted fits; the balanced fits give the same outcome.
2. **Choice: inner folds.** "Fruit-grouped inner folds of the outer training data" is implemented as `GroupKFold(3)` over
   `fruit_id` of the outer training sessions, scored by macro-F1, as the shipped candidate families and the nested stacker.
3. **Choice: features.** `date` is one-hot over the training dates (unseen date = all zeros); `order` = intake flag (first session
   of the fruit among all 315 sessions of `audit/sessions.csv`) and the session's rank; numeric features of T and T+S are
   standardized inside the pipeline; the sensor input of T+S is the log of the three session class probabilities (clipped at 1e-6).
4. **Choice: partitions.** Partition 0 uses the registered CPU knock CNN (`p0cpu`), partitions 1-9 the GPU refits, as in Table 4.
   Metadata-only models have no CNN, so their partition 0 is simply `fold_p0`.
5. **Choice: summary.** The ten-partition value is the mean over 10 partitions x 5 folds of the fold-level score (the Table-4
   estimate type); its interval is the corrected resampled t interval of that mean (Nadeau-Bengio, n_test/n_train = 0.25, as for
   H1-H3). Pooled and primary-partition values are also written.
6. Threads: B1, B2 (T vs T+S, LODO) and B4 run with `OMP_NUM_THREADS=4` (as run_all.sh) and regenerate bit-identically; every B3
   refit and every date-probe fit runs single-threaded (threadpoolctl). A first multi-threaded run of the date probe was not
   bit-reproducible for the 1280-dimensional RGB-embedding probes (9 of 1100 fold-level values differed by up to 0.06 between two
   runs); the shipped probe tables are from the single-threaded version, which regenerates identically. Everything was run on the authors' CPU machine; no GPU was used.

## B1 (metadata-only negative controls)

7. **Addition:** the timing model T of B2 (date + days + order, logistic regression) is also reported as a B1 control.
8. **Addition:** untuned reproductions of Reviewer 5's quick check (one-hot date LR with C = 1; depth-3 tree on days; depth-4 tree
   on date + days) are reported beside the nested models.
9. **Choice: uniform random** is the expectation over 2000 draws per partition (seed 42); no interval is given for it.
10. **Addition:** for the two-class task, besides M-order (plan), M-date, M-days, M-date+days, T and the label-free rule "a later
    session is not Unripe" are reported; the Table-4 procedures are scored on the two-class task from their shipped outer-fold
    probabilities (P(Ripe) + P(Overripe) > 0.5, as `fusion_pipeline.metrics2`), and each Table-4 procedure is contrasted with
    each control (`procedure_minus_control.csv`).

## B2 (sensor information beyond acquisition timing)

11. **Finding, no refit needed for single sensors and the mean rule.** The shipped nested pipeline (`src/nested_selection/nsel.py`)
    already produces inner out-of-fold probabilities for every candidate family, including the knock CNN: for outer fold k, the
    inner prediction of training fold j comes from the fold-pair fit that excluded folds {k, j} (`intermediate_v14/fits/<p>/*.npz`
    `pair_ab`, `intermediate_v14/cnn/cnn_<p>_pair_ab.npy`, `intermediate_v14/cnn_cpu_p0/cnn_common_pair_ab.npy`). B2 uses these
    directly, with the nested family chosen for outer fold k (the choice is recomputed exactly as `nsel.evaluate` and the
    resulting outer probabilities are asserted equal to `results/v17/matched_space_session_oof.parquet`). No model and no knock
    CNN was retrained.
12. **Departure: four-sensor stacking.** The nested stacker has no shipped inner out-of-fold output, and the plan's fallback
    ("refit the sensor model inside the outer training fold") would require fits that hold out three folds, including knock-CNN
    retraining. Instead, for outer fold k and training fold j, the stacker alone (`nsel.fit_stacker`, same C grid) is refitted on
    the inner probabilities of the three folds other than {k, j} and applied to fold j's inner probabilities. The probability of a
    fold-j session never comes from a model fitted on that session's label, but the base-model probabilities of the other folds,
    on which this stacker is fitted, come from fold-pair fits that included fold j (a second-order dependence). This is the closest
    leakage-free alternative available without retraining.
13. **Departure: leave-one-capture-date-out (a).** (i) The knock CNN is not retrained (plan), so under LODO sound is represented
    by the classical family chosen most often by the nested family selection among the classical sound families
    (`results/v14/family_selection_frequency.csv`: logistic regression, 5 of the 13 classical selections). (ii) The sensor models
    under LODO are the v1.3 development families (thermal SVM-RBF, multispectral LR, RGB EfficientNet-B0 probe), not the nested
    family selection, because nested selection would need fold-pair fits per held-out date. (iii) To keep fruit grouping, the
    training set for a held-out date excludes every fruit with any session on that date. (iv) Besides M-days (plan), M-order and
    T are scored under LODO.
14. **Addition: within-date stratified evaluation** (no refit; the alternative R5 offered in M1 ii): macro-F1 within each capture
    date with more than one class (10 dates, 138 sessions), weighted by session count, for the shipped Table-4 predictions and
    the B1/B2 models; contrasts T+S minus T and S minus M-days / T with the ten-partition mean difference and a primary-partition
    fruit-cluster bootstrap interval (conditional on the fitted predictions). This is a supporting analysis; the plan's wording
    rule is applied to D_s only.
15. **Choice / addition: date probe (b).** Session-mean features of each sensor (thermal 67, multispectral 121, sound 265, RGB
    hand-crafted 95, RGB EfficientNet-B0 1280), standardized balanced LR as the Section-4.7 batch probe, ten fruit partitions.
    Added: the date probe within Unripe sessions and within Ripe/Overripe sessions, and a "label only" reference (the probe fitted
    on the one-hot class). The pooled balanced accuracy (mean and range over partitions) is the primary probe value; the interval
    column is computed from fold-level balanced accuracies, which for the 18-date target average only over the dates present in
    the fold and are therefore higher than the pooled values; read it as an indication only.

## B3 (Ripe vs Overripe, endpoint sessions, within batch)

16. **Choice: population.** "Endpoint sessions" follows the repository definition (`results/v21/anchor_sessions.csv`: not the intake
    anchor): 106 of the 109 Ripe/Overripe evaluation sessions (the 3 others are Ripe sessions that are their fruit's intake anchor).
    **Reduction:** Reviewer 5's 109-session population is reported for the metadata controls only (M-date, M-days); the sensor
    procedures were not rerun on it.
17. **Departure: knock CNN.** The knock CNN is not retrained within batch or for two classes. Its two-class probability is
    P(Overripe) / (P(Ripe) + P(Overripe)) of the shipped three-class fold-grouped fits of the same partition (outer fits for the
    test fold, fold-pair fits for the inner predictions). These fits never saw a held-out fruit but were trained on all three
    batches and all three classes of the training folds, so the CNN candidate is not "within batch". It enters the sound family
    selection as in Table 4; "sound (classical families only)" and "sound (knock CNN only)" are reported as sensitivity rows.
18. **Choice: training data and selection.** Classical candidates are refitted on the captures of the population sessions of the
    batch in the training folds (`b3_fits.py`); the nested family choice per outer fold is made on the inner predictions pooled
    over the three batches (one family per fold, fitted separately in each batch). None of the 450 within-batch training sets
    (10 partitions x 3 batches x 15 splits) had a single class, and no fit needed the fallback of `b3_fits.py` (0 fits).
19. Per-batch values are point estimates (pooled within the batch, mean and range over the ten partitions); intervals are given for
    the pooled-over-batches contrasts only, as in the plan.

## B4 (elapsed-time reference under LOBO)

20. **Choice: unit and model selection.** Models are fitted at the session level (round 4's T1 was fitted on recordings). Besides
    each learner tuned separately (tree, LR), a "tuned" model chooses the learner and its hyper-parameter by the inner CV (higher
    inner macro-F1; ties: tree). Unweighted primary, balanced as sensitivity.
21. **Choice: features.** "Days since the fruit's intake session" = date minus the date of the fruit's first session in
    `audit/sessions.csv`; on the 104 sessions it is asserted equal to round 4's T1 feature.
22. **Reconciliation note.** Reviewer 5's untuned depth-2 tree on days (109 sessions) is reproduced for Mature and Overmature but not
    for Immature (see SUMMARY); the reviewer's code is not available, so the source of the difference cannot be determined.
