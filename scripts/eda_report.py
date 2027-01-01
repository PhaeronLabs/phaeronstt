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

# Section

def overview(text, troles, dur, full_durations: bool):
  spk, gen = role_col(text, troles, "speaker"), role_col(text, troles, "gender")
  dist, state = role_col(text, troles, "district"), role_col(text, troles, "state")
  g = text.groupby("language")
  out = pd.DataFrame({"utterances": g.size()})
  if full_durations:  # a sample's hours would be misleading here
    out["hours"] = dur.groupby("language")["duration_s"].sum() / 3600
  if spk:
    out["speakers"] = g[spk].nunique()
    out["median utts/speaker"] = text.groupby(["language", spk]).size().groupby("language").median()
  if gen:
    out["% female"] = g[gen].apply(lambda s: pct(s.astype(str).str.lower().str.startswith("f")))
  if state:
    out["states"] = g[state].nunique()
  if dist:
    out["districts"] = g[dist].nunique()
  out["% empty transcript"] = g["is_empty"].apply(pct)
  return out.sort_values("utterances", ascending=False)

def durations(dur):
  g = dur.groupby("language")["duration_s"]
  out = pd.DataFrame({f"p{q}": g.quantile(q / 100) for q in (1, 5, 50, 95, 99)})
  out["max"] = g.max()
  out["% < 1 s"] = g.apply(lambda s: pct(s < 1))
  out["% > 20 s"] = g.apply(lambda s: pct(s > 20))
  out["% > 30 s"] = g.apply(lambda s: pct(s > 30))
  return out

def code_switching(text):
  g = text.groupby("language")
  words = g[["n_latin_words", "n_native_words", "n_mixed_script_words", "n_words"]].sum()
  return pd.DataFrame({
    "% utts with Latin words": g["n_latin_words"].apply(lambda s: pct(s > 0)),
    "% Latin words": 100 * words["n_latin_words"] / words["n_words"].clip(lower=1),
    "% mixed-script words": 100 * words["n_mixed_script_words"] / words["n_words"].clip(lower=1),
    "% utts with >1 script": g["n_scripts"].apply(lambda s: pct(s > 1)),
    "dominant script": g["dominant_script"].agg(lambda s: s.value_counts().index[0]),
    "dominant share %": g["dominant_script"].agg(lambda s: 100 * s.value_counts(normalize=True).iloc[0]),
  })

def conventions(text, counters):
  g = text.groupby("language")
  out = pd.DataFrame({
    "% with tags": g["n_tags"].apply(lambda s: pct(s > 0)),
    "% with digits": g["has_digits"].apply(pct),
    "% zero-width chars": g["has_zero_width"].apply(pct),
    "% not NFC": g["nfc_changes"].apply(pct),
  })
  tags = {lang: ", ".join(f"`{t}` {n:,}" for t, n in list(c.get("tags", {}).items())[:8])
    for lang, c in counters.items()}
  out["top tags"] = pd.Series(tags)
  return out

def inventory_row(chars: Counter) -> dict:
  counts = np.array(sorted(chars.values(), reverse=True), dtype=float)
  cum = np.cumsum(counts) / counts.sum()
  return {
    "unique chars": len(counts),
    "chars for 99.9%": int(np.searchsorted(cum, 0.999) + 1),
    "chars for 99.99%": int(np.searchsorted(cum, 0.9999) + 1),
    "punctuation": " ".join(ch for ch in chars if unicodedata.category(ch)[0] in "PS")[:80]
  }

def char_inventory(counters):
  rows, union = {}, Counter()
  for lang, c in counters.items():
    chars = Counter(c.get("chars", {}))
    union.update(chars)
    rows[lang] = inventory_row(chars)
  if union:
    rows["ALL"] = inventory_row(union)
  return pd.DataFrame(rows).T

def ctc_feasibility(dur):
  d = dur[dur["duration_s"] > 0].copy()
  d["chars_per_s"] = d["n_chars"] / d["duration_s"]
  d["frames"] = np.floor(d["duration_s"] / FRAME_S)
  d["chars_per_frame"] = d["n_chars"] / d["frames"].clip(lower=1)
  g = d.groupby("language")
  out = pd.DataFrame({
    "chars/s p50": g["chars_per_s"].median(),
    "chars/s p99": g["chars_per_s"].quantile(0.99),
    "chars/frame p99": g["chars_per_frame"].quantile(0.99),
    "% chars > frames": g["chars_per_frame"].apply(lambda s: pct(s > 1)),
    "% suspicious (<2 or >30 chars/s)": g["chars_per_s"].apply(lambda s: pct((s < 2) | (s > 30))),
  })
  return out, d

def audio_quality(audio):
  a = audio.dropna(subset=["duration_s"]) if "duration_s" in audio else pd.DataFrame()
  if a.empty:
      return pd.DataFrame()
  g = a.groupby("language")
  return pd.DataFrame({
    "sample hours": g["duration_s"].sum() / 3600,
    "sample rates": g["sample_rate"].agg(lambda s: ", ".join(f"{int(k)}" for k in s.value_counts().index)),
    "% multichannel": g["channels"].apply(lambda s: pct(s > 1)),
    "rms dBFS p50": g["rms_dbfs"].median(),
    "% clipped (>0.1%)": g["clip_frac"].apply(lambda s: pct(s > 0.001)),
    "speech frac p50": g["speech_frac"].median(),
    "lead sil p95 s": g["lead_silence_s"].quantile(0.95),
    "trail sil p95 s": g["trail_silence_s"].quantile(0.95),
    "snr est p10 dB": g["snr_est_db"].quantile(0.10),
    "bandwidth99 p50 Hz": g["bandwidth99_hz"].median(),
    "% narrowband (<4 kHz)": g["bandwidth99_hz"].apply(lambda s: pct(s < 4000)),
    "% decode errors": g["decode_error"].apply(lambda s: pct(s.notna())) if "decode_error" in a else 0.0,
  })


def speaker_split(text, troles, dur):
  spk = role_col(text, troles, "speaker")
  if not spk or dur.empty or len(dur) != len(text):
    return pd.DataFrame()
  bucket = text[spk].astype(str).map(lambda s: zlib.crc32(s.encode()) % 100)
  split = np.where(bucket < 90, "train", np.where(bucket < 95, "valid", "test"))
  hours = dur.assign(split=split).groupby(["language", "split"])["duration_s"].sum().unstack() / 3600
  return hours[[c for c in ("train", "valid", "test") if c in hours]]

# Figures

def figures(dur, ctc_df, text, troles, fig_dir: Path) -> list[str]:
  fig_dir.mkdir(parents=True, exist_ok=True)
  made = []
  if not dur.empty:
    fig, ax = plt.subplots(figsize=(8, 4))
    for lang, s in dur.groupby("language")["duration_s"]:
        ax.hist(s.clip(upper=40), bins=80, histtype="step", density=True, label=lang)
    ax.set(xlabel="duration (s, clipped at 40)", ylabel="density", title="Utterance duration")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(fig_dir / "durations.png", dpi=120); plt.close(fig)
    made.append("durations.png")
  if not ctc_df.empty:
    fig, ax = plt.subplots(figsize=(8, 4))
    langs = sorted(ctc_df["language"].unique())
    ax.boxplot([ctc_df.loc[ctc_df.language == l, "chars_per_s"].clip(upper=40) for l in langs],
                tick_labels=langs, showfliers=False)
    ax.set(ylabel="letters per second", title="Speaking rate (transcript letters / audio second)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout(); fig.savefig(fig_dir / "speaking_rate.png", dpi=120); plt.close(fig)
    made.append("speaking_rate.png")
  spk = role_col(text, troles, "speaker")
  if spk:
    fig, ax = plt.subplots(figsize=(8, 4))
    for lang, sub in text.groupby("language"):
      counts = np.sort(sub.groupby(spk).size().values)
      ax.plot(counts, np.arange(1, len(counts) + 1) / len(counts), label=lang)
    ax.set(xscale="log", xlabel="utterances per speaker", ylabel="fraction of speakers", title="Speaker CDF")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(fig_dir / "speakers.png", dpi=120); plt.close(fig)
    made.append("speakers.png")
  return made

def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--data", default="data/eda")
  ap.add_argument("--out", default="experiments/eda")
  args = ap.parse_args()
  data, out = Path(args.data), Path(args.out)
  out.mkdir(parents=True, exist_ok=True)

  text, troles, counters = load(data / "text")
  audio, _, _ = load(data / "audio")
  if text.empty and audio.empty:
    raise SystemExit(f"nothing in {data}/text or {data}/audio: run eda_collect.py first")
  if text.empty:  # audio sample also carries transcript stats
    text, troles = audio, {}
  dur, dur_source = duration_series(text, troles, audio)

  md = ["# Vaani EDA report", "",
    f"Text pass: {len(text):,} utterances, {text.language.nunique()} languages. "
    f"Audio sample: {len(audio):,} utterances. Durations from: {dur_source}.", ""]
  ov = overview(text, troles, dur, full_durations=dur_source.startswith("metadata"))
  ov.to_csv(out / "summary.csv")
  md += ["## 1. Coverage", "", md_table(ov), ""]

  if not dur.empty:
    md += ["## 2. Durations (s)", "", f"Source: {dur_source}.", "", md_table(durations(dur)), ""]
  md += ["## 3. Code-switching and scripts", "",
    "Latin words are words written in Latin script. English loanwords written in a native script "
    "are NOT detected here; check them by reading samples.", "", md_table(code_switching(text)), ""]
  for lang, c in counters.items():
    latin = list(c.get("latin_words", {}).items())[:30]
    if latin:
      md.append(f"- **{lang}** top Latin words: " + ", ".join(f"{w} ({n:,})" for w, n in latin))
  md += ["", "## 4. Transcript conventions", "", md_table(conventions(text, counters)), ""]
  if counters:
    md += ["## 5. Character inventory (tokenizer input)", "", md_table(char_inventory(counters)), ""]
  ctc_df = pd.DataFrame()
  if not dur.empty:
    ctc_tbl, ctc_df = ctc_feasibility(dur)
    md += ["## 6. Speaking rate and CTC feasibility", "",
      f"Encoder frame = {FRAME_S * 1000:.0f} ms. CTC needs at least one frame per output token "
      "(two for repeated tokens). Letters per frame is an upper bound for BPE tokens per frame.", "",
      md_table(ctc_tbl), ""]
  sp = speaker_split(text, troles, dur)
  if not sp.empty:
    md += ["## 7. Speaker-disjoint split (90/5/5 by speaker hash), hours", "", md_table(sp), ""]
  aq = audio_quality(audio)
  if not aq.empty:
    md += ["## 8. Audio quality (sample)", "",
    "`bandwidth99` is the frequency under which 99% of energy lies. Telephone audio is band-limited "
    "to about 3.4 kHz (narrowband) or 7 kHz (wideband).", "", md_table(aq), ""]

  figs = figures(dur, ctc_df, text, troles, out / "figures")
  if figs:
    md += ["## Figures", ""] + [f"![{f}](figures/{f})" for f in figs] + [""]

  samples = text.groupby("language").apply(lambda s: s.sample(min(len(s), 8), random_state=0), include_groups=False).reset_index(level=0) # type: ignore
  md += ["## Random transcripts (read these)", ""]
  for lang, sub in samples.groupby("language"):
    md.append(f"**{lang}**")
    md += [f"- {t}" for t in sub["text"]]
    md.append("")

  (out / "report.md").write_text("\n".join(md), encoding="utf-8")
  print(f"wrote {out / 'report.md'} ({len(figs)} figures)")


if __name__ == "__main__":
  main()