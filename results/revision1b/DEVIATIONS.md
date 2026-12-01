# Revision 1b: deviations from and additions to `docs/ANALYSIS_PLAN_revision1b.md`

## B5-B7 (representation-matched comparison, thermal and capture-count controls, knock-CNN hardware and seeds)

Written 1 December 2026 with the results. Nothing planned for B5-B7 was dropped; the choices below are those the plan left open, and the
departures are stated with their size.

### B5. Representation-matched comparison

1. **Feature sets.** The plan quotes "thermal 67/70, multispectral 121/136, RGB hand-crafted 100". The feature sets used are exactly those
   of the submitted candidates (`src/nested_selection/cands.py::load`): thermal 67, multispectral 121 (`full`), sound 265 recording
   features, RGB 95 hand-crafted (`features_rgb.parquet` has 110 columns, of which 15 are metadata/QC). No feature was added or removed.
2. **Learners.** (a) L2 logistic regression: median imputation (no feature has missing values, so it has no effect), standardization,
   `class_weight="balanced"`, C in {0.01, 0.1, 1, 10, 100} (the grid of B1). LightGBM: "fixed grid of the submitted candidate space" was
   implemented as the four distinct LightGBM configurations of the submitted candidates (thermal `lgbm`, multispectral `lightgbm`, sound
   `lgbm`, RGB `hc_lgbm`), one of which is chosen per outer fold by the inner CV. Inner CV: fruit-grouped 3-fold on the outer training
   captures, capture macro-F1 (as the submitted candidates). Only outer fits are needed (no family selection), so no fold-pair fits were made.
3. **Embeddings (b).** The round-5 embeddings are documented in the package (`docs/round5/`, md5 list) but kept on the GPU host. Four files
   were copied (md5 verified against `docs/round5/emb_md5_list.txt`) and are not shipped (75 MB); `R5_EMB` points the refit at them. One
   encoder per sensor was probed, the round-5 primary one: DINOv2-base `pooler` for thermal (`padsq_fixed20to40C`), multispectral
   (`band8`, the eight band embeddings concatenated, 6144 dimensions, as in round 5) and RGB (`padsq`); BEATs W150 `maskedmean` for sound,
   averaged over the knocks of each recording (one row per analysed recording). The secondary round-5 encoders (SigLIP, CLIP, PANNs, AST,
   CLAP, wav2vec2, HuBERT) were not probed. The RGB EfficientNet-B0 and MobileNetV2 probes equal the submitted candidates
   (`efficientnetb0_probe`, `mobilenetv2_probe`), so their shipped outer-fold fits were used, not refitted.
4. **Probe grid boundary.** The probe grid C in {0.001, 0.01, 0.1} (submitted RGB probe and round-5 head) was kept; its upper end was
   chosen in 132 of 200 outer folds of the round-5 probes (`probe_inner_choices.csv`), so the probes may be slightly under-fitted.
5. **Pipeline ranking** beside (a) and (b): the registered development pipelines (`fixed_*`) and the nested selection procedures
   (`nestedfam_*`) of `results/v17`, registered manifest (partition 0 with the CPU knock CNN).
6. Fits run single-threaded inside each worker (results do not depend on `OMP_NUM_THREADS`).

### B6(a). Thermal

7. **No recorded ambient temperature.** The deposit contains no air-temperature value (fruit table, thermal `metadata.csv`, JPG trailers;
   `thermal_facts.csv`). The only ambient value available is the image-derived background median of each frame (`ambient_c = bg_median`,
   the "ambient" of Table 1). Session ambient = its mean over the session's thermal frames; it was subtracted from the 15 absolute-temperature
   features (`abs_cols` of `src/thermal/thermal_models.py`); the other 52 features are relative or geometric and were kept. Because the proxy
   comes from the same frames, this is a normalization to the frame background, not to an independent air temperature.
8. **Refit scope.** All four thermal candidates were refitted on the modified features (5 outer + 10 fold-pair fits per partition, ten
   partitions) and the thermal procedure re-selected by nested family selection (reimplemented for thermal only; on the shipped fits it
   reproduces `nestedfam_thermal` and `fixed_thermal` of `results/v17` exactly). The original arms are the shipped fits.
9. **Addition (not in the plan):** an "ambient proxy only" arm (the submitted `ambient_only` ablation, logistic regression on the frame
   background median) on the ten partitions, and a descriptive table of the session ambient proxy by batch and label.
10. **Deposit facts.** The JPG trailer is a proprietary Fotric format. A naive reading (signed 16-bit array of the CSV geometry right after the
   first JPEG end-of-image marker) aligns with the CSV in 643 of 2174 files; the other files were not decoded. Emissivity and
   reflected-temperature settings could not be located in the binary header without the vendor's specification; we report them as unknown.

### B6(b). Capture count

11. **Pipelines.** The registered development pipelines (`fixed_*`, families fixed in v1.3) and the two designated fusions. The nested
   selection procedures were not recomputed with k captures, because that would also require subsampling the inner (fold-pair) predictions.
12. **Stacking.** The registered stacker of each outer fold (fitted on the full-capture inner predictions) is applied to the k-capture outer
   session probabilities, i.e. "fewer captures at deployment"; the stacker is not refitted on k-capture inner predictions.
13. **Draws.** One set of 20 draws per k (numpy `default_rng([42, k, r])`), shared by all partitions and estimates, so fusions combine the same
   drawn captures. A sound capture is one recording (knock -> recording mean, as in the pipeline); sound sessions have one or two recordings,
   so k = 2 equals all captures for sound and k = 1 changes 163 sound sessions.

### B7. Knock-CNN hardware and seeds

14. **(a) scope.** Recomputed under the all-GPU manifest: every ten-partition summary of v14 (Table S13, S14 intervals), v19 (Tables 3-4,
   S20-S22; the shipped `p0_gpu_check`), the 50-fold single-sensor ranking, the revision-1 label-policy intervals (shipped with both manifests)
   and B6(b). The other revision-1b analyses (B1-B4) are not covered by this file.
15. **(b) seed 42 and the manifest.** Seed 42 is the shipped GPU fit set `intermediate_v14/cnn` (all ten partitions on the GPU host), so all five
   seeds share one hardware; the registered mixed-manifest values are reported beside them. Seeds 1-4 used `cnn_part_seed.py`, identical to
   `cnn_part.py` except for the seed variable (six seed-42 refits byte-identical to the shipped fits). The four seeds ran as four concurrent
   processes on one GPU (deterministic cuDNN).
16. **(b) estimates.** As planned: sound (development pipeline and selection procedure) and H1-H3. To save time `nsel.evaluate` fitted only the
   four-sensor stacker (`stack_subsets`), the only stacker H1-H3 need; the seed-42 run reproduces `results/v17` and `results/v19/p0_gpu_check`
   exactly (asserted).
17. **Shipped form of the seed fits.** The 600 knock-level arrays are shipped as four compressed archives
   (`results/revision1b/b7_knock_seeds/fits/knock_cnn_seed<s>.npz`, 27 MB) rather than 600 `.npy` files.
