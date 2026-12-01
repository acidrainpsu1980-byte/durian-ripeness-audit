"""Revision 1b, B7(b): knock-CNN seed variability on all ten partitions, one hardware (GPU host; src/revision1b/knock_seeds).

Knock-CNN fits: seed 42 = the shipped GPU fits intermediate_v14/cnn (all ten partitions, i.e. the all-GPU manifest); seeds 1-4 =
results/revision1b/b7_knock_seeds/fits/knock_cnn_seed<s>.npz (cnn_part_seed.py on the same host, environment and settings; six
seed-42 refits were byte-identical to the shipped fits, seed42_check.csv). Everything else (classical fits, nested selection,
stacking) is the shipped pipeline (nsel.evaluate, four-sensor stacking only). Estimates: fixed_sound, nestedfam_sound and the three
key comparisons H1 (thermal+sound+RGB mean vs sound), H2 (four-sensor stacking vs sound), H3 (nested-selected configuration vs
nested-selected single sensor). The seed-42 run is asserted equal to results/v17 (partitions p0-p9).
Seed variability = SD over the five seeds (42, 1, 2, 3, 4) of each ten-partition summary; reported beside the registered values
(results/v19, mixed manifest) and the seed-42 all-GPU values (results/v19/p0_gpu_check).
usage (repo root): python src/revision1b/b7_hardware/seed_eval.py OUTDIR [NJOBS]
writes OUTDIR/seed_session_oof.parquet, OUTDIR/seed_estimates.csv, OUTDIR/seed_contrasts.csv, OUTDIR/seed_variability.csv
"""
import os, sys, tempfile, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common_b57 as common  # noqa: E402
import cands, nsel  # noqa: E402
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits

IV = os.path.join(common.ROOT, "intermediate_v14"); SF = os.path.join(common.ROOT, "results", "revision1b", "b7_knock_seeds", "fits")
SEEDS = [42, 1, 2, 3, 4]; MODS = nsel.MODS
EST = {"fixed_sound": "sound|fixed", "nestedfam_sound": "sound|nested_family", "fixed_thermal+sound+rgb|mean": "thermal+sound+rgb|mean",
       "fixed_thermal+multispectral+sound+rgb|stacking": "thermal+multispectral+sound+rgb|stacking",
       "nested_cfg_nestedfam": "nested_selected_configuration", "nested_single_nestedfam": "nested_selected_single"}
COMP = [("H1", "fixed_thermal+sound+rgb|mean", "fixed_sound"), ("H2", "fixed_thermal+multispectral+sound+rgb|stacking", "fixed_sound"),
        ("H3", "nested_cfg_nestedfam", "nested_single_nestedfam")]


def run(seed, P, tmp):
    warnings.filterwarnings("ignore")
    with threadpool_limits(4):       # thread count of the shipped run (run_all.sh OMP_NUM_THREADS=4)
        if seed == 42: cdir = f"{IV}/cnn"
        else:
            cdir = f"{tmp}/seed{seed}"; os.makedirs(cdir, exist_ok=True); z = np.load(f"{SF}/knock_cnn_seed{seed}.npz")
            for k in z.files:
                if k.startswith(f"cnn_{P}_"): np.save(f"{cdir}/{k}.npy", z[k])
        E = common.sessions(); ST = E[["session_id", "fruit_id", "y"]].copy()
        pr = nsel.Preds(P, f"{IV}/fits", cdir, "cnn_{P}_{kind}_{arg}.npy", f"{IV}/features_sound_knocks.parquet", cands.load("sound")[0].file.values)
        out, ch, fold = nsel.evaluate(pr, ST, stack_subsets=[tuple(MODS)])
    rows = []
    for e, k in EST.items():
        t = pd.DataFrame(out[k], columns=common.CL); t.insert(0, "y", ST.y.values); t.insert(0, "outer_fold", fold); t.insert(0, "fruit_id", ST.fruit_id.values)
        t.insert(0, "session_id", ST.session_id.values); t.insert(0, "estimate", e); t.insert(0, "partition", P); t.insert(0, "seed", seed); rows.append(t)
    return pd.concat(rows)


if __name__ == "__main__":
    out = sys.argv[1]; nj = int(sys.argv[2]) if len(sys.argv) > 2 else 5; os.makedirs(out, exist_ok=True)
    jobs = [(s, P) for s in SEEDS for P in common.PARTS]
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(nj) as ex:
        S = pd.concat(list(ex.map(run, *zip(*jobs), [tmp] * len(jobs))), ignore_index=True)
    E = common.sessions(); y = E.y.values; fr = E.fruit_id.values
    v17 = pd.read_parquet(os.path.join(common.ROOT, "results", "v17", "matched_space_session_oof.parquet"))
    for P in common.PARTS:
        for e in EST:
            a = S[(S.seed == 42) & (S.partition == P) & (S.estimate == e)][common.CL].values
            b = v17[(v17.partition == P) & (v17.estimate == e)].sort_values("session_id")[common.CL].values
            assert np.abs(a - b).max() < 1e-9, (P, e, np.abs(a - b).max())
    S.to_parquet(f"{out}/seed_session_oof.parquet", index=False)
    erows, crows = [], []
    for s in SEEDS:
        Ss = S[S.seed == s].drop(columns="seed")
        B, SUM, folds = common.summarize(Ss, y)
        erows += [dict(seed=s, **r) for r in SUM.to_dict("records")]
        for cid, c, r in COMP: crows.append(dict(seed=s, id=cid, **common.contrast(folds, c, r, common.PARTS, Ss, y, fr)))
    ES, CS = pd.DataFrame(erows), pd.DataFrame(crows)
    ES.to_csv(f"{out}/seed_estimates.csv", index=False); CS.to_csv(f"{out}/seed_contrasts.csv", index=False)
    reg = pd.read_csv(os.path.join(common.ROOT, "results", "v19", "estimates_summary.csv")).set_index("estimate")
    gpu = pd.read_csv(os.path.join(common.ROOT, "results", "v19", "p0_gpu_check", "estimates_summary.csv")).set_index("estimate")
    rc = pd.read_csv(os.path.join(common.ROOT, "results", "v19", "comparisons_macro_f1.csv")).set_index("id")
    gc = pd.read_csv(os.path.join(common.ROOT, "results", "v19", "p0_gpu_check", "comparisons_macro_f1.csv")).set_index("id")
    V = []
    for e in EST:
        g = ES[ES.estimate == e].set_index("seed")
        for q, rq in [("ten_foldmean_f1_mean", "ten_foldmean_f1_mean"), ("ten_pooled_f1_mean", "ten_pooled_f1_mean"), ("primary_pooled_f1", "primary_pooled_f1")]:
            v = g.loc[SEEDS, q].values
            V.append(dict(item=e, quantity=q, registered_mixed=reg.loc[e, rq] if rq else np.nan, all_gpu_seed42=v[0], seeds_1_4=";".join(f"{x:.4f}" for x in v[1:]),
                          mean_5_seeds=v.mean(), sd_5_seeds=v.std(ddof=1), min_5_seeds=v.min(), max_5_seeds=v.max(), unit="macro-F1"))
    for cid, c, r in COMP:
        g = CS[CS.id == cid].set_index("seed")
        for q, rq in [("d_f1_pp", "nb_d_f1_pp"), ("d_f1_ci_lo_pp", "nb_f1_ci_lo_pp"), ("d_f1_ci_hi_pp", "nb_f1_ci_hi_pp"), ("primary_pooled_d_f1_pp", "primary_pooled_d_f1_pp")]:
            v = g.loc[SEEDS, q].values
            V.append(dict(item=f"{cid}: {c} vs {r}", quantity=q, registered_mixed=rc.loc[cid, rq] if rq else np.nan, all_gpu_seed42=v[0],
                          seeds_1_4=";".join(f"{x:.3f}" for x in v[1:]), mean_5_seeds=v.mean(), sd_5_seeds=v.std(ddof=1), min_5_seeds=v.min(), max_5_seeds=v.max(), unit="pp"))
        V.append(dict(item=f"{cid}: {c} vs {r}", quantity="seeds whose corrected interval includes 0", registered_mixed=float(rc.loc[cid, "nb_f1_ci_lo_pp"] <= 0 <= rc.loc[cid, "nb_f1_ci_hi_pp"]),
                      all_gpu_seed42=float(g.loc[42, "d_f1_ci_lo_pp"] <= 0 <= g.loc[42, "d_f1_ci_hi_pp"]), seeds_1_4="", mean_5_seeds=float(((g.d_f1_ci_lo_pp <= 0) & (g.d_f1_ci_hi_pp >= 0)).sum()),
                      sd_5_seeds=np.nan, min_5_seeds=np.nan, max_5_seeds=np.nan, unit="count of 5 (mean_5_seeds column)"))
    for e in EST:   # check: seed 42 all-GPU = results/v19/p0_gpu_check
        assert abs(ES[(ES.seed == 42) & (ES.estimate == e)].ten_foldmean_f1_mean.iloc[0] - gpu.loc[e, "ten_foldmean_f1_mean"]) < 1e-12, e
    for cid, _, _ in COMP: assert abs(CS[(CS.seed == 42) & (CS.id == cid)].d_f1_ci_lo_pp.iloc[0] - gc.loc[cid, "nb_f1_ci_lo_pp"]) < 1e-9, cid
    pd.DataFrame(V).to_csv(f"{out}/seed_variability.csv", index=False)
    print(pd.DataFrame(V).round(4).to_string(index=False))
