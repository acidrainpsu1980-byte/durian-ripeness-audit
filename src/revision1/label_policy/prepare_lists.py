"""RA3: recording exclusion lists for the knock-CNN refits and the control-draw table.

  python src/revision1/label_policy/prepare_lists.py [KITDIR]
Writes $LP_OUT/control_sessions.csv (set, draw, seed, session_id, batch, label; 20 draws x 3 sets) and, in KITDIR/lists (default
$LP_OUT/cnn_lists): none.txt (the 106 wrong-session recordings, never trained on), <set>.txt and ctrl_<set>_dNN.txt (the 106 plus the
recordings of the removed sessions), and KITDIR/jobs.txt (one fit per line: <variant>|<partition>:outer:<k> or <variant>|lobo:<batch>).
Controls: the three set lists equal the shipped results/v20/cnn_exclude_<set>.txt.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lp_common as lp

if __name__ == "__main__":
    kit = sys.argv[1] if len(sys.argv) > 1 else f"{lp.OUT}/cnn_lists"; os.makedirs(f"{kit}/lists", exist_ok=True); os.makedirs(lp.OUT, exist_ok=True)
    Q = lp.question_sets(); D = lp.control_draws(Q); D.to_csv(f"{lp.OUT}/control_sessions.csv", index=False)
    man = pd.read_csv("data/sound_recording_manifest.csv")
    base = set(open("data/sound_exclude_wrong_session.txt").read().split()); assert len(base) == 106
    def write(name, sessions):
        extra = set(man.file[man.session_id.isin(sessions)]) - base
        open(f"{kit}/lists/{name}.txt", "w").write("\n".join(sorted(base | extra)) + "\n"); return len(extra)
    n = {"none": write("none", set())}
    for s in lp.SETS:
        n[s] = write(s, lp.qset(Q, s))
        assert open(f"{kit}/lists/{s}.txt").read() == open(f"results/v20/cnn_exclude_{s}.txt").read(), s
        for i in range(1, lp.N_DRAWS + 1):
            n[f"ctrl_{s}_d{i:02d}"] = write(f"ctrl_{s}_d{i:02d}", set(D.session_id[(D.set == s) & (D.draw == i)]))
    jobs = [f"{v}|lobo:{b}" for v in ["none"] + lp.SETS for b in ["Immature", "Mature", "Overmature"]]
    jobs += [f"{v}|{P}:outer:{k}" for P in lp.PARTS for v in ["none"] + lp.SETS for k in range(5)]
    jobs += [f"ctrl_{s}_d{i:02d}|p0:outer:{k}" for i in range(1, lp.N_DRAWS + 1) for s in lp.SETS for k in range(5)]
    # addition to the plan (DEVIATIONS.md): the same control draws leave-one-batch-out (deletion variability of CDR-RO)
    jobs += [f"ctrl_{s}_d{i:02d}|lobo:{b}" for i in range(1, lp.N_DRAWS + 1) for s in lp.SETS for b in ["Immature", "Mature", "Overmature"]]
    open(f"{kit}/jobs.txt", "w").write("\n".join(jobs) + "\n")
    pd.Series(n, name="recordings_removed_beyond_the_106").rename_axis("variant").to_csv(f"{lp.OUT}/cnn_lists_summary.csv")
    print(len(jobs), "fits;", {k: v for k, v in n.items() if not k.startswith("ctrl")})
