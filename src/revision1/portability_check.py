"""Revision 1, RA4 (portability; Reviewer 4): machine-specific paths in the code, and a guarded run of the planning script.

usage (repo root):
  python src/revision1/portability_check.py scan [OUT]    -> OUT/path_scan.csv, OUT/path_scan_summary.csv
  python src/revision1/portability_check.py guard [OUT]   -> OUT/guard_runs.csv, OUT/guard_compare.txt
OUT defaults to results/revision1/power (REV1_POWER_OUT overrides).

scan   every tracked text file under src/ plus run_all.sh and Makefile is searched, line by line, at the base commit
       (REV1_BASE, default bac094e = v2.3.2 + plan; skipped if git or the commit is not available) and in the working tree, for
       A  absolute machine-specific paths: /Users/, /root/, /home/, /Volumes/, /mnt/, /scratch, /content/, /kaggle/, a drive letter,
          or an artifact-store path (.claude-science, artifacts/proj_);
       B  home-relative paths (~/..., expanduser);
       C  a working-directory layout that is not the repository layout (a directory named durian_ripeness_repo).
       Class A is what the reviewer reported and what is fixed; B and C are listed with their status.
       The scan fails (exit 1) if a class-A line is left in the working tree.
guard  runs src/protocol/power_analysis.py in a subprocess in which pandas.read_csv / pandas.read_parquet refuse any path that
       is not inside the repository (FileNotFoundError, as on a machine where only the repository exists) and record every path read:
       once the version of the base commit, once the working-tree version; then compares the regenerated power_analysis.csv and
       power_halfwidth_scaling.csv with docs/protocol (src/audit/compare_tables.py) and the figure with the shipped one pixel by pixel.
       A guard is used because on the authors' machine the three absolute paths exist and cannot be hidden from the process.
"""
import os, sys, re, subprocess, json, tempfile, shutil
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
BASE = os.environ.get("REV1_BASE", "bac094e")
PAT = {
    "A_absolute": re.compile(r"(/Users/|/root/|/home/[A-Za-z0-9_]|/Volumes/|/mnt/|/scratch\b|/content/|/kaggle/|\b[A-Z]:\\\\|\.claude-science|artifacts/proj_)"),
    "B_home_relative": re.compile(r"(expanduser|[\"'`\s(=]~/)"),
    "C_layout": re.compile(r"durian_ripeness_repo"),
}
STATUS = {  # status of the classes that are listed but not edited
    "B_home_relative": "kept: default work directory of the GPU extraction host; the script is not run by run_all.sh and its md5 is the "
                       "provenance record in docs/round5/emb_md5_list.txt, so it is not edited",
    "C_layout": "kept: the script assumes a working layout in which the repository is a directory named durian_ripeness_repo (next to "
                "the script directory, or under ~/durian_r5 on the GPU host); not invoked by run_all.sh",
}
SELF = {"src/revision1/portability_check.py", "src/revision1/power_summary.py"}     # these two files name the patterns in their text


def tracked():
    try:
        out = subprocess.run(["git", "-C", REPO, "ls-files", "src", "run_all.sh", "Makefile"], capture_output=True, text=True, check=True).stdout.split("\n")
        files = [f for f in out if f]
    except Exception:
        files = []
    walk = [os.path.relpath(os.path.join(d, f), REPO) for d, _, fs in os.walk(os.path.join(REPO, "src")) for f in fs
            if "__pycache__" not in d and (not files or os.sep + "revision1" in d)]
    return sorted(set(files) | set(walk) | ({"run_all.sh", "Makefile"} if not files else set()))


def text_of(path, version):
    if version == "worktree":
        p = os.path.join(REPO, path)
        if not os.path.exists(p): return None
        b = open(p, "rb").read()
    else:
        r = subprocess.run(["git", "-C", REPO, "show", f"{version}:{path}"], capture_output=True)
        if r.returncode != 0: return None
        b = r.stdout
    if b"\0" in b[:4096]: return None
    return b.decode("utf-8", errors="replace")


def scan(out):
    have_base = subprocess.run(["git", "-C", REPO, "cat-file", "-e", BASE + "^{commit}"], capture_output=True).returncode == 0
    rows = []; nfiles = {}
    for version in ([BASE] if have_base else []) + ["worktree"]:
        n = 0
        for f in tracked():
            if f in SELF: continue
            t = text_of(f, version)
            if t is None: continue
            n += 1
            for i, line in enumerate(t.split("\n"), 1):
                for cls, rx in PAT.items():
                    if rx.search(line):
                        t_ = line.strip()
                        if cls == "A_absolute":                 # do not copy the author-specific directory into the result file
                            t_ = re.sub(r"(['\"])(/[^/'\"]+/)[^'\"]*/([^/'\"]+)\1", r"\1\2<...>/\3\1", t_)
                        rows.append(dict(version=version, file=f, line=i, pattern_class=cls, text=t_[:160]))
        nfiles[version] = n
    S = pd.DataFrame(rows, columns=["version", "file", "line", "pattern_class", "text"])
    S["status_in_worktree"] = [STATUS.get(c, "removed in revision 1" if v != "worktree" else "PRESENT") for c, v in zip(S.pattern_class, S.version)]
    S.to_csv(f"{out}/path_scan.csv", index=False)
    summ = S.groupby(["version", "pattern_class"]).agg(lines=("line", "size"), files=("file", "nunique"))
    full = pd.MultiIndex.from_product([list(nfiles), list(PAT)], names=["version", "pattern_class"])
    summ = summ.reindex(full, fill_value=0).reset_index()
    summ["files_scanned"] = summ.version.map(nfiles); summ.to_csv(f"{out}/path_scan_summary.csv", index=False)
    print(summ.to_string(index=False))
    left = S[(S.version == "worktree") & (S.pattern_class == "A_absolute")]
    assert len(left) == 0, left
    return S


GUARD = r'''
import os, sys, json, runpy, traceback
import pandas as pd
REPO = os.path.realpath(sys.argv[1]); SCRIPT = sys.argv[2]; LOG = sys.argv[3]
reads = []
def _wrap(fn, name):
    def g(path, *a, **k):
        p = os.path.realpath(os.fspath(path)) if isinstance(path, (str, os.PathLike)) else None
        inside = p is not None and (p == REPO or p.startswith(REPO + os.sep))
        reads.append(dict(reader=name, path=os.path.relpath(p, REPO) if inside else "<outside the repository>", inside_repo=bool(inside)))
        if p is not None and not inside:
            raise FileNotFoundError(2, "No such file or directory (guard: path outside the repository)")
        return fn(path, *a, **k)
    return g
pd.read_csv = _wrap(pd.read_csv, "read_csv"); pd.read_parquet = _wrap(pd.read_parquet, "read_parquet")
res = dict(completed=False, error=None, error_line=None)
try:
    sys.argv = [SCRIPT]; runpy.run_path(SCRIPT, run_name="__main__"); res["completed"] = True
except BaseException as e:
    tb = [f for f in traceback.extract_tb(e.__traceback__) if f.filename == SCRIPT]
    res["error"] = type(e).__name__ + ": " + str(e)[:120]; res["error_line"] = tb[-1].lineno if tb else None
res["reads"] = reads; json.dump(res, open(LOG, "w"), indent=1)
'''


def guard(out):
    import numpy as np
    from matplotlib import image as mpimg
    tmp = tempfile.mkdtemp(prefix="rev1_portability_", dir=os.environ.get("REV1_TMP") or None)
    gpy = os.path.join(tmp, "guard.py"); open(gpy, "w").write(GUARD)
    env = dict(os.environ, MPLBACKEND="Agg"); rows = []; cmp_txt = []
    versions = []
    b = text_of("src/protocol/power_analysis.py", BASE)
    if b is not None:
        sp = os.path.join(tmp, "power_analysis_base.py"); open(sp, "w").write(b); versions.append((BASE, sp))
    versions.append(("worktree", os.path.join(REPO, "src", "protocol", "power_analysis.py")))
    for name, script in versions:
        o = os.path.join(tmp, f"protocol_{name}"); log = os.path.join(tmp, f"guard_{name}.json")
        subprocess.run([sys.executable, gpy, REPO, script, log], cwd=REPO, env=dict(env, PROTOCOL_OUT=o), capture_output=True, text=True)
        r = json.load(open(log)); R = pd.DataFrame(r["reads"])
        c = subprocess.run([sys.executable, "src/audit/compare_tables.py", "docs/protocol", o, "power_analysis.csv", "power_halfwidth_scaling.csv"],
                           cwd=REPO, capture_output=True, text=True)
        cmp_txt.append(f"## power_analysis.py of {name}: compare_tables.py docs/protocol <regenerated> (exit {c.returncode})\n{c.stdout}")
        png, pdf = os.path.join(o, "power_curve.png"), os.path.join(o, "power_curve.pdf")
        d = ""
        if os.path.exists(png):
            new = mpimg.imread(png); old = mpimg.imread(os.path.join(REPO, "docs", "protocol", "power_curve.png"))
            d = float(np.abs(new - old).max()) if new.shape == old.shape else "shape differs"
        rows.append(dict(version=name, completed=r["completed"], error=r["error"] or "", error_line=r["error_line"] if r["error_line"] else "",
                         reads_inside_repo=int(R.inside_repo.sum()), reads_outside_repo_refused=int((~R.inside_repo).sum()),
                         files_read="; ".join(sorted(set(R.path[R.inside_repo]))),
                         csv_identical_to_shipped=c.returncode == 0, figure_png_and_pdf_written=os.path.exists(png) and os.path.exists(pdf),
                         figure_max_abs_pixel_diff_vs_shipped_png=d))
    G = pd.DataFrame(rows)
    G.to_csv(f"{out}/guard_runs.csv", index=False); open(f"{out}/guard_compare.txt", "w").write("\n".join(cmp_txt))
    print(G.T.to_string()); print("\n".join(cmp_txt))
    w = G[G.version == "worktree"].iloc[0]
    assert w.completed and w.reads_outside_repo_refused == 0 and w.csv_identical_to_shipped and w.figure_png_and_pdf_written
    shutil.rmtree(tmp)


if __name__ == "__main__":
    mode = sys.argv[1]; out = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else os.environ.get("REV1_POWER_OUT", "results/revision1/power"))
    os.makedirs(out, exist_ok=True); os.chdir(REPO)
    {"scan": scan, "guard": guard}[mode](out)
