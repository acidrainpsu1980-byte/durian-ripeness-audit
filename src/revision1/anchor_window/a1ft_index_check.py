"""Revision 1, RA1: does the BEATs fine-tuning arm A1ft (src/foundation/beats_ft.py, round 5) depend on the anchor window?

beats_ft.py reads the anchor table only to build two knock masks (lines "is_base", "fr_with_base", "is_ep"); its training rows are
`is_ep & train fruits & label in {Ripe, Overripe}` and its test rows `is_ep & test fruits`. No baseline knock, mean or standard
deviation enters the fit. This script rebuilds the two index sets of every job with the same statements, for the anchor table of one
window, and writes their sizes and a SHA-256 of the sorted indices; equal hashes under W0 and W1 mean the fit is the same fit.
usage: python a1ft_index_check.py <repo> <V21 dir with anchor_sessions.csv> OUT.json      (no model is trained)
"""
import os, sys, json, hashlib
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); V21 = sys.argv[2]; OUT = sys.argv[3]
# ---- as beats_ft.py (knocks, labels, splits), with the anchor table of the window
knock = pd.read_parquet(f"{REPO}/work/raw/sound/features_sound_knocks.parquet")
rec2 = pd.read_parquet(f"{REPO}/work/raw/sound/handoff/rec2_meta.parquet")
kf = knock.file.map(rec2.set_index("file")["fold_fruit"]).values.astype(int)
_fy = pd.read_csv(f"{REPO}/work/raw/sound/handoff/file_label_common.csv").set_index("file").iloc[:, 0]; _new = knock.file.map(_fy)
yk = np.where(_new.notna(), _new.fillna(-1).values, knock.y.values).astype(int)
EXCL = set(open(f"{REPO}/work/raw/sound/handoff/exclude_recordings.txt").read().split()); keep = ~knock.file.isin(EXCL).values
man = pd.read_csv(f"{REPO}/data/sound_recording_manifest.csv").set_index("file")
sess = knock.file.map(man.session_id); assert sess.notna()[keep].all()
fruit = sess.str.split("_").str[0].astype(float).values
A = pd.read_csv(f"{V21}/anchor_sessions.csv"); anc_sess = set(A.session_id[A.anchor])
is_base = keep & sess.isin(anc_sess).values
fr_with_base = set(fruit[is_base])
is_ep = keep & ~sess.isin(anc_sess).values & np.isin(fruit, list(fr_with_base))
batch = knock.Maturity_Stage.values
h = lambda ix: hashlib.sha256(np.sort(ix).astype(np.int64).tobytes()).hexdigest()
res = {"n_base_knocks": int(is_base.sum()), "n_fruits_with_base": len(fr_with_base), "n_endpoint_knocks": int(is_ep.sum()), "jobs": {}}
for kind, args in [("lobo", ["Immature", "Mature", "Overmature"]), ("outer", ["0", "1", "2", "3", "4"])]:
    for arg in args:
        if kind == "lobo": tr_f = batch != arg; te_f = batch == arg
        else: k = int(arg); tr_f = kf != k; te_f = kf == k
        tr = np.flatnonzero(is_ep & tr_f & np.isin(yk, [1, 2])); te = np.flatnonzero(is_ep & te_f)
        res["jobs"][f"{kind}:{arg}"] = dict(n_train=int(len(tr)), n_test=int(len(te)), train_sha256=h(tr), test_sha256=h(te))
json.dump(res, open(OUT, "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k != "jobs"}))
