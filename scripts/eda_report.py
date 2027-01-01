import argparse
import json
import unicodedata
import zlib
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FRAME_S = 0.04

# Helper Functions

def pct(s: pd.Series) -> float:
  return 100 * s.mean() if len(s) else float("nan")


def md_table(df: pd.DataFrame, floatfmt: str = "{:,.2f}") -> str:
  def fmt(v):
    if isinstance(v, (float, np.floating)):
        if pd.isna(v):
            return ""
        return f"{int(v):,}" if float(v).is_integer() and abs(v) >= 1 else floatfmt.format(v)
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    return str(v)
  cols = [df.index.name or ""] + list(df.columns)
  lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
  lines += ["| " + " | ".join([str(i)] + [fmt(v) for v in row]) + " |" for i, row in df.iterrows()]
  return "\n".join(lines)


def load(dir_:Path) -> tuple[pd.DataFrame, dict, dict]:
  files = sorted(dir_.glob("*.parquet"))
  if not files:
    return pd.DataFrame(), {}, {}
  df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
  roles = {f.stem: json.loads(f.with_suffix(".roles.json").read_text(encoding="utf-8")) for f in files
    if f.with_suffix(".roles.json").exists()}
  counters = {f.stem.split(".")[0]: json.loads(f.read_text(encoding="utf-8"))
    for f in dir_.glob("*.counters.json")}
  return df, roles, counters


def role_col(df: pd.DataFrame, roles: dict, role: str) -> str | None:
  names = {r.get(role) for r in roles.values()} - {None}
  return next((n for n in names if n in df.columns), None)

def duration_series(text: pd.DataFrame, troles: dict, audio: pd.DataFrame) -> tuple[pd.DataFrame, str]:
  col = role_col(text, troles, "duration")
  if col and pd.api.types.is_numeric_dtype(text[col]):
      d = text[["language", "n_chars"]].assign(duration_s=text[col].astype(float))
      if d["duration_s"].median() > 1000:  # stored in milliseconds
          d["duration_s"] /= 1000
      return d, f"metadata column `{col}` (all utterances)"
  if not audio.empty and "duration_s" in audio:
      return audio[["language", "n_chars", "duration_s"]].dropna(), "decoded audio sample"
  return pd.DataFrame(), "unavailable"
