"""Revision 1, RA4: replacement for the power figure (manuscript Figure 6) that shows the sensitivity of the fruit-level planning
calculation to the variance source and to the decision rule.  Reads the tables written by power_sensitivity.py; computes nothing new.

usage (repo root): python src/revision1/power_figure.py   -> results/revision1/power/Figure6_power_sensitivity.{png,pdf}
(REV1_POWER_OUT overrides the directory that is read and written)

a  power against endpoint sessions for a true gain of +7 pp (the planning target of docs/protocol): normal model under the complete
   criterion (ii) (solid) and under rule (i), lower bound of the 95% interval above zero (thin dashed); points = simulation with the
   registered computation under (ii), 1,000 simulated harvests per point, Wilson 95% intervals.
b  endpoint sessions for 80% power for +5, +7 and +10 pp: filled marker rule (ii) with the resampling interval of the scaling
   constant, open marker rule (i); dotted line and grey number = the requirement tabulated so far (F1 variability, rule (i)).
"""
import os
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

OUT = os.environ.get("REV1_POWER_OUT", "results/revision1/power")
K = pd.read_csv(f"{OUT}/scaling_constants.csv"); SIM = pd.read_csv(f"{OUT}/power_simulation.csv"); PL = pd.read_csv(f"{OUT}/planning_numbers.csv")
SRC = ["R6 - CDR-RO", "F3 - CDR-RO", "F1 - CDR-RO"]                     # focal first
NAME = {"R6 - CDR-RO": "anchored fusion (R6)", "F3 - CDR-RO": "concatenation fusion (F3)", "F1 - CDR-RO": "probability-mean fusion (F1)"}
COL = {"R6 - CDR-RO": "#0072B2", "F3 - CDR-RO": "#E69F00", "F1 - CDR-RO": "#6E6E6E"}
LW = {"R6 - CDR-RO": 1.8, "F3 - CDR-RO": 1.1, "F1 - CDR-RO": 1.1}
GREY = "#888888"; INK = "#333333"; SPF = 104 / 103; TARGET = 7

mpl.rcParams.update({
    "font.family": "sans-serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 6,
    "ytick.labelsize": 6, "axes.linewidth": 0.6, "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.dpi": 200, "savefig.dpi": 300, "savefig.bbox": "tight", "axes.titleweight": "normal", "axes.titlelocation": "left",
    "lines.linewidth": 1.2, "patch.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42})


def power_model(rule, delta, n, k):
    a = k.c_halfwidth / np.sqrt(n)
    t = a if rule == "ci_excl0" else np.maximum(3.0, np.maximum(a, k.c_perm05 / np.sqrt(n)))
    return norm.cdf((delta - t) / (k.c_halfwidth / (1.96 * np.sqrt(n))))


# the two panel titles are claims: test them against the tables before drawing
w = SIM.pivot_table(index=["delta_target_pp", "n_fruits"], columns="variance_source", values="power_sim_complete")
assert (w[SRC[0]] <= w[SRC[1:]].min(axis=1)).all() and K.set_index("variance_source").c_halfwidth.idxmax() == SRC[0]
q = PL.pivot_table(index=["delta_pp", "variance_source"], columns="rule", values="sessions_80pct")
rule_effect = (q.complete / q.ci_excl0).max(); src_effect = (q.ci_excl0.xs(SRC[0], level=1) / q.ci_excl0.xs("F1 - CDR-RO", level=1)).min()
assert src_effect > rule_effect, (src_effect, rule_effect)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(width_ratios=[1.1, 1.0], wspace=0.5))

# ---------------------------------------------------------------- a: power curves, +7 pp
ns = np.linspace(60, 1280, 500)
for s in SRC[::-1]:
    k = K[K.variance_source == s].iloc[0]; z = 3 if s == SRC[0] else 2
    ax.plot(ns, power_model("ci_excl0", TARGET, ns / SPF, k), color=COL[s], lw=0.7, ls=(0, (4, 2)), zorder=z)
    ax.plot(ns, power_model("complete", TARGET, ns / SPF, k), color=COL[s], lw=LW[s], zorder=z)
    g = SIM[(SIM.variance_source == s) & (SIM.delta_target_pp == TARGET)]
    ax.errorbar(g.n_sessions, g.power_sim_complete, yerr=[g.power_sim_complete - g.power_sim_complete_lo, g.power_sim_complete_hi - g.power_sim_complete],
                fmt="o", ms=3.2, mfc=COL[s], mec="white", mew=0.4, ecolor=COL[s], elinewidth=0.6, zorder=z + 2)
ax.axhline(0.8, color=GREY, lw=0.6, ls=":", zorder=1)
ax.axvline(104, color=GREY, lw=0.6, ls="--", zorder=1)
ax.text(120, 0.012, "present study (104)", fontsize=7, color=GREY, va="bottom", ha="left")
ax.text(1285, 0.815, "80% power", fontsize=7, color=GREY, ha="right", va="bottom")
ax.set_xlim(40, 1290); ax.set_ylim(0, 1.0); ax.set_xticks([200, 400, 600, 800, 1000, 1200])
ax.set_xlabel("Endpoint sessions in the new harvest"); ax.set_ylabel(f"Power, true gain +{TARGET} pp macro-F1")
h1 = [mpl.lines.Line2D([], [], color=COL[s], lw=LW[s], label=NAME[s]) for s in SRC]
l1 = ax.legend(handles=h1, loc="lower right", bbox_to_anchor=(1.0, 0.30), fontsize=7, handlelength=1.6, labelspacing=0.45, borderaxespad=0.0,
               title="Variability of CDR-RO versus", title_fontsize=7, alignment="left")
ax.add_artist(l1)
h2 = [mpl.lines.Line2D([], [], color=INK, lw=1.2, label="complete criterion"),
      mpl.lines.Line2D([], [], color=INK, lw=0.7, ls=(0, (4, 2)), label="interval excludes zero only"),
      mpl.lines.Line2D([], [], color=INK, lw=0, marker="o", ms=3.2, mec="white", mew=0.4, label="simulation, complete criterion")]
ax.legend(handles=h2, loc="lower right", bbox_to_anchor=(1.0, 0.07), fontsize=7, handlelength=1.6, labelspacing=0.45, borderaxespad=0.0)
ax.set_title("Power for a true gain of +7 pp, by source of variability")
ax.text(-0.17, 1.05, "a", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")

# ---------------------------------------------------------------- b: sessions for 80% power
DELTAS = [5, 7, 10]; off = {SRC[0]: 0.27, SRC[1]: 0.0, SRC[2]: -0.27}; ypos = {5: 2, 7: 1, 10: 0}; dr = 0.055
for d in DELTAS:
    ref = PL[(PL.variance_source == "F1 - CDR-RO") & (PL.rule == "ci_excl0") & (PL.delta_pp == d)].iloc[0].sessions_80pct
    bx.plot([ref, ref], [ypos[d] - 0.49, ypos[d] + 0.40], color=GREY, lw=0.6, ls=":", zorder=1)
    bx.text(ref, ypos[d] - 0.51, f"{ref:.0f}", fontsize=7, color=GREY, ha="center", va="top")
    for s in SRC:
        y0 = ypos[d] + off[s]
        r1 = PL[(PL.variance_source == s) & (PL.rule == "ci_excl0") & (PL.delta_pp == d)].iloc[0]
        r2 = PL[(PL.variance_source == s) & (PL.rule == "complete") & (PL.delta_pp == d)].iloc[0]
        bx.plot([r2.sessions_80pct_c_lo, r2.sessions_80pct_c_hi], [y0 + dr, y0 + dr], color=COL[s], lw=0.9, alpha=0.6, solid_capstyle="butt", zorder=2)
        bx.plot(r2.sessions_80pct, y0 + dr, "o", ms=3.8, mfc=COL[s], mec=COL[s], mew=0.8, zorder=4)
        bx.plot(r1.sessions_80pct, y0 - dr, "o", ms=3.8, mfc="white", mec=COL[s], mew=0.8, zorder=3)
        if s == SRC[0]:
            bx.text(r2.sessions_80pct, y0 + dr + 0.09, f"{r2.sessions_80pct:.0f}", fontsize=7, color=COL[s], ha="center", va="bottom")
xmax = PL[PL.rule == "complete"].sessions_80pct_c_hi.max()
bx.set_ylim(-1.45, 2.62); bx.set_xlim(0, xmax * 1.04)
bx.set_yticks([ypos[d] for d in DELTAS]); bx.set_yticklabels([f"+{d} pp" for d in DELTAS], fontsize=8); bx.tick_params(axis="y", length=0)
bx.set_ylabel("True gain in macro-F1", y=0.62); bx.set_xlabel("Endpoint sessions for 80% power")
hb = [mpl.lines.Line2D([], [], color=INK, lw=0.9, marker="o", ms=3.8, mfc=INK, mec=INK, label="complete criterion (bar: 95% interval, variability)"),
      mpl.lines.Line2D([], [], color=INK, lw=0, marker="o", ms=3.8, mfc="white", mec=INK, mew=0.8, label="interval excludes zero only"),
      mpl.lines.Line2D([], [], color=GREY, lw=0.6, ls=":", label="tabulated so far (F1 variability)")]
bx.legend(handles=hb, loc="lower left", bbox_to_anchor=(0.0, 0.0), fontsize=7, handlelength=1.6, labelspacing=0.45, borderaxespad=0.3)
bx.set_title("Sessions needed for 80% power, by source and rule")
bx.text(-0.2, 1.05, "b", transform=bx.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")

fig.savefig(f"{OUT}/Figure6_power_sensitivity.png"); fig.savefig(f"{OUT}/Figure6_power_sensitivity.pdf", metadata={"CreationDate": None})

# render check: no overlapping text boxes
fig.canvas.draw(); r = fig.canvas.get_renderer()
texts = [(t, t.get_window_extent(r)) for t in fig.findobj(mpl.text.Text) if t.get_text().strip() and t.get_visible()]
over = [(a.get_text(), b.get_text()) for i, (a, ba) in enumerate(texts) for b, bb in texts[i + 1:] if ba.overlaps(bb)]
print("overlapping text boxes:", over)
