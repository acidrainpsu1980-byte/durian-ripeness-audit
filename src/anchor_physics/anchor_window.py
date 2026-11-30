"""Revision 1, RA1 (docs/ANALYSIS_PLAN_revision1.md): temporal window of the intake anchor.

  W0  registered rule (rounds 1-7): anchor = earliest capture session of the fruit with days_from_recorded_harvest <= 4 (no lower
      bound); every other session is treated as an endpoint by complement. This is the default everywhere and reproduces v2.3.2.
  W1  intended rule: intake = earliest capture session with 0 <= days_from_recorded_harvest <= 4. A session captured before the
      logged harvest date (days < 0) has contradictory records and gets the status `uncertain`: it is neither an anchor nor an
      endpoint. Every other session is an endpoint.
prepare.py writes anchor_sessions.csv; under DURIAN_ANCHOR_WINDOW=W1 the file carries a `status` column (intake | endpoint |
uncertain) and uncertain_recordings.txt lists the knock recordings of the uncertain sessions. A file without `status` (the shipped
W0 file) is read as registered: no session is uncertain and endpoint == ~anchor, so every script behaves exactly as shipped.
No label is read here.
"""
import os
import pandas as pd

WINDOWS = ("W0", "W1")


def window():
    w = os.environ.get("DURIAN_ANCHOR_WINDOW", "W0"); assert w in WINDOWS, w; return w


def rule(first, days, w):
    """first: bool (earliest session of the fruit), days: days_from_recorded_harvest -> anchor, uncertain (bool Series)"""
    anchor = first & (days <= 4)
    if w == "W0": return anchor, pd.Series(False, index=anchor.index)
    return anchor & (days >= 0), days < 0


def read(path):
    """anchor_sessions.csv -> DataFrame with bool columns anchor, uncertain, endpoint (endpoint = neither anchor nor uncertain)"""
    A = pd.read_csv(path); A["anchor"] = A.anchor.astype(bool)
    A["uncertain"] = (A.status == "uncertain") if "status" in A else False
    A["endpoint"] = ~A.anchor & ~A.uncertain
    assert not (A.anchor & A.uncertain).any()
    return A


def file_window(A):
    return "W1" if "status" in A else "W0"


def uncertain_recordings(out):
    f = os.path.join(out, "uncertain_recordings.txt")
    return set(open(f).read().split()) if os.path.exists(f) else set()
