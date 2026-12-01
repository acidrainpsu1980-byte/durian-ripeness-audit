"""Revision 1b, B6(a), part 1: what the deposit says about the thermal data (Reviewer 5, M4 and m7).

Reads every thermal CSV and JPG of dataset_clean_thermal.zip (DURIAN_DATA_ROOT) and records, per file pair:
  CSV : shape, min / max, number of distinct values, smallest step between distinct values, decimals printed, unit check;
  JPG : size, JPEG end-of-image markers, the camera strings in the trailer after the first end-of-image marker, whether that
        trailer starts with a signed 16-bit little-endian array of the CSV geometry (396 x 528), its distinct values and range, whether
        raw and CSV values map one to one, and the least-squares line CSV = a + b * raw (R^2, max |residual|): decoded where R^2 > 0.99
        (then the embedded array is compared with the CSV for resolution); the vendor format is undocumented, so other files stay undecoded;
        a byte search for plain-text acquisition parameters (emissivity, reflected / atmospheric temperature, distance, humidity).
usage: DURIAN_DATA_ROOT=<zips> python src/revision1b/b6_thermal/thermal_facts.py OUTDIR
writes OUTDIR/thermal_files.csv (one row per CSV/JPG pair) and OUTDIR/thermal_facts.csv (summary rows: fact, value)
"""
import io, os, re, sys, zipfile
import numpy as np, pandas as pd

ROOT = os.environ["DURIAN_DATA_ROOT"]; OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
z = zipfile.ZipFile(os.path.join(ROOT, "dataset_clean_thermal.zip"))
names = [n for n in z.namelist() if not n.startswith("__MACOSX") and not n.endswith("/")]
csvs = sorted(n for n in names if n.endswith("_thermal.csv") or re.search(r"_thermal_\d+\.csv$", n))
KEYS = [b"missiv", b"EMISS", b"eflect", b"REFLECT", b"tmospher", b"ATMOS", b"istance", b"umidit", b"AnalyzIR"]
folds = pd.read_csv(f"{REPO}/data/durian_mm_capture_folds.csv"); analysed = set(folds[folds.modality == "thermal"].zip_member)
rows = []
for c in csvs:
    M = pd.read_csv(io.BytesIO(z.read(c)), header=None).values.astype(np.float64)
    txt = z.read(c)[:20000].decode("ascii", "ignore"); dec = max((len(t.split(".")[1]) for t in re.findall(r"\d+\.\d+", txt)), default=0)
    u = np.unique(M); st = np.diff(u)
    r = dict(csv=c, in_analysis=c in analysed, h=M.shape[0], w=M.shape[1], csv_min=u[0], csv_max=u[-1], csv_n_unique=len(u),
             csv_min_step=float(st.min()) if len(st) else np.nan, csv_median_step=float(np.median(st)) if len(st) else np.nan, csv_decimals=dec)
    j_name = c[:-4] + ".jpg"
    if j_name in names:
        j = z.read(j_name); eoi = [m.start() for m in re.finditer(b"\xff\xd9", j)]
        r.update(jpg=j_name, jpg_bytes=len(j), jpg_eoi_markers=len(eoi), exif=b"Exif\x00\x00" in j[:65536])
        tr = j[eoi[0] + 2:] if eoi else b""; n = M.size * 2
        r["trailer_bytes"] = len(tr)
        cam = re.findall(rb"Fotric [0-9A-Za-z]+|FOTRIC[ A-Za-z.]*", tr); r["camera_strings"] = ";".join(sorted(set(x.decode() for x in cam)))
        ser = re.search(rb"Fotric [0-9A-Za-z]+\x00\x00\x00.([0-9]{6,})", tr, re.S); r["serial"] = ser.group(1).decode() if ser else ""
        r["param_keywords_found"] = ";".join(k.decode() for k in KEYS if k in j)
        if len(tr) >= n:
            A = np.frombuffer(tr[:n], dtype="<i2").astype(np.float64)
            pairs = len(set(zip(A.tolist(), M.ravel().tolist())))
            X = np.c_[np.ones(A.size), A]; coef, *_ = np.linalg.lstsq(X, M.ravel(), rcond=None); res = M.ravel() - X @ coef
            r.update(raw_n_unique=len(np.unique(A)), one_to_one=bool(pairs == len(np.unique(A)) == len(u)), raw_min=A.min(), raw_max=A.max(), fit_intercept_F=coef[0], fit_slope_F_per_count=coef[1],
                     fit_r2=1 - res.var() / M.ravel().var() if M.ravel().var() > 0 else np.nan, fit_max_abs_resid_F=np.abs(res).max(),
                     fit_rmse_F=np.sqrt(np.mean(res ** 2)))
    rows.append(r)
F = pd.DataFrame(rows); F.to_csv(f"{OUT}/thermal_files.csv", index=False)
meta = pd.read_csv(io.BytesIO(z.read("dataset_clean_thermal/metadata.csv")))
A = F[F.in_analysis]
D = F[F.fit_r2 > 0.99]
q = lambda s, p: float(np.nanpercentile(s, p))
facts = [("zip_csv_files", len(F)), ("zip_jpg_files", int(F.jpg.notna().sum())), ("analysed_csv_files", len(A)),
         ("metadata_csv_columns", ";".join(meta.columns)), ("csv_shapes", ";".join(sorted(set(f"{h}x{w}" for h, w in zip(F.h, F.w))))),
         ("csv_value_min_all", F.csv_min.min()), ("csv_value_max_all", F.csv_max.max()),
         ("csv_value_min_celsius_if_F", (F.csv_min.min() - 32) * 5 / 9), ("csv_value_max_celsius_if_F", (F.csv_max.max() - 32) * 5 / 9),
         ("csv_decimals_max", int(F.csv_decimals.max())),
         ("csv_n_unique_median_analysed", q(A.csv_n_unique, 50)), ("csv_n_unique_p1_analysed", q(A.csv_n_unique, 1)), ("csv_n_unique_p99_analysed", q(A.csv_n_unique, 99)),
         ("csv_n_unique_min_analysed", int(A.csv_n_unique.min())), ("csv_n_unique_max_analysed", int(A.csv_n_unique.max())),
         ("csv_median_step_F_median_analysed", q(A.csv_median_step, 50)), ("csv_min_step_F_min_analysed", float(A.csv_min_step.min())),
         ("jpg_with_exif", int(F.exif.fillna(False).sum())), ("jpg_camera_strings", ";".join(sorted(set(";".join(F.camera_strings.dropna()).split(";")) - {""}))),
         ("jpg_distinct_serials", ";".join(sorted(set(F.serial.dropna()) - {""}))),
         ("jpg_with_param_keywords", int((F.param_keywords_found.fillna("") != "").sum())),
         ("jpg_trailer_bytes_median", q(F.trailer_bytes, 50)),
         ("decoded_linear_r2_gt_0.99_all", int((F.fit_r2 > 0.99).sum())), ("decoded_linear_r2_gt_0.99_analysed", int((A.fit_r2 > 0.99).sum())),
         ("decoded_one_to_one_with_csv", int((D.one_to_one).sum())), ("decoded_raw_more_levels_than_csv", int((D.raw_n_unique > D.csv_n_unique).sum())),
         ("decoded_slope_F_per_count_median", q(D.fit_slope_F_per_count, 50)), ("decoded_slope_F_per_count_min", float(D.fit_slope_F_per_count.min())),
         ("decoded_slope_F_per_count_max", float(D.fit_slope_F_per_count.max())), ("decoded_intercept_F_median", q(D.fit_intercept_F, 50)),
         ("decoded_rmse_F_median", q(D.fit_rmse_F, 50)), ("decoded_max_abs_resid_F_max", float(D.fit_max_abs_resid_F.max()))]
pd.DataFrame(facts, columns=["fact", "value"]).to_csv(f"{OUT}/thermal_facts.csv", index=False)
print(pd.DataFrame(facts, columns=["fact", "value"]).to_string())
