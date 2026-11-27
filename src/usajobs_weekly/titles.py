"""Worst job titles: the week's least plain-language titles, each with a plainer version.

Code dedupes the week's titles (case and spacing ignored), so one LLM call sees every distinct title.
Claude picks the least plain ones and says why; then, for each, writes a plain title from that posting's
Duties section with a supporting quote. Code checks the picked title is a real posting title and the quote
is word for word in that posting's Duties section; anything that fails is dropped.
"""
from __future__ import annotations

import re

import pandas as pd

SHOW = 10      # titles in the email
ASK = 18       # picked by Claude, so a few can fail the checks and still leave SHOW


def norm_title(t) -> str:
    return re.sub(r"\s+", " ", str(t or "")).strip().lower()


def distinct_titles(wk: pd.DataFrame) -> pd.DataFrame:
    """One row per distinct title (case/spacing ignored): the title as most often written, how many postings
    use it, and the first such posting (for the link, agency and duties)."""
    d = wk[~wk["positionOpeningStatus"].eq("Job canceled")].copy()
    d["_k"] = d["positionTitle"].map(norm_title)
    d = d[d["_k"] != ""]
    as_written = d.groupby("_k")["positionTitle"].agg(lambda s: s.value_counts().index[0])
    first = d.drop_duplicates("_k").set_index("_k")
    out = first.assign(positionTitle=as_written, copies=d.groupby("_k").size()).reset_index()
    return out.sort_values("_k").reset_index(drop=True)
