"""Step 2 of the EDA: one row of statistics per utterance, saved as parquet.

Two passes, because the transcribed part alone is hundreds of GB of audio:

  text   every utterance, metadata + transcript only. Parquet column projection
         means audio bytes are never downloaded. Fast; full coverage.
  audio  a capped sample per language (--max-hours), decoded for duration,
         loudness, silence, clipping and bandwidth.

    python -m scripts.eda_collect --mode text  --languages Kannada Hindi Telugu English
    python -m scripts.eda_collect --mode audio --languages Kannada Hindi Telugu English --max-hours 3

Outputs data/eda/{mode}/{language}.parquet (+ {language}.counters.json for text).
Already-finished languages are skipped, so an interrupted run can be restarted.
"""

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from src.eda import audio as audio_stats
from src.eda import text as text_stats
from src.eda.source import guess_columns, open_language, schema

load_dotenv()

REPO = os.getenv("HF_REPO", "ARTPARK-IISc/Vaani-transcription-part")
TOP_K = 3000  # entries kept per counter


def parse_overrides(pairs: list[str]) -> dict[str, str]:
  return dict(p.split("=", 1) for p in pairs)


def collect_language(args, lang: str, out_dir: Path) -> None:
  cols = schema(args.repo, lang, args.data_files)
  roles = guess_columns(list(cols), parse_overrides(args.col))
  if "text" not in roles or (args.mode == "audio" and "audio" not in roles):
    raise SystemExit(f"{lang}: could not find columns {roles}; pass --col ROLE=COLUMN")
  meta_cols = [c for c in cols if c != roles.get("audio")]
  projection = meta_cols if args.mode == "text" else None

  rows: list[dict] = []
  counters: defaultdict[str, Counter] = defaultdict(Counter)
  hours, t0, errors, done = 0.0, time.time(), 0, False

  for split, ds in open_language(args.repo, lang, args.data_files, projection):
    if done:
      break
    for ex in ds:
      transcript = ex.get(roles["text"]) or ""
      row = {"language": lang, "split": split}
      row.update({c: ex[c] for c in meta_cols if isinstance(ex.get(c), (str, int, float, bool)) or ex.get(c) is None})
      row["text"] = transcript
      row.update(text_stats.analyze(transcript))
      if args.mode == "text":
        text_stats.update_counters(transcript, counters)
      else:
        try:
          x, sr, channels = audio_stats.decode(ex[roles["audio"]]["bytes"])
          row.update(audio_stats.analyze(x, sr), channels=channels)
          hours += row["duration_s"] / 3600
        except Exception as e:
          errors += 1
          row["decode_error"] = str(e)[:200]
      rows.append(row)
      if len(rows) % 5000 == 0:
        print(f"  {lang}: {len(rows):,} rows, {time.time() - t0:.0f}s")
      if (args.max_rows and len(rows) >= args.max_rows) or (args.max_hours and hours >= args.max_hours):
        done = True
        break

  df = pd.DataFrame(rows)
  df.to_parquet(out_dir / f"{lang}.parquet", index=False)
  (out_dir / f"{lang}.roles.json").write_text(json.dumps(roles), encoding="utf-8")
  if args.mode == "text":
    top = {k: dict(c.most_common(TOP_K)) for k, c in counters.items()}
    (out_dir / f"{lang}.counters.json").write_text(json.dumps(top, ensure_ascii=False), encoding="utf-8")
  print(f"{lang}: {len(df):,} rows, {errors} decode errors, {time.time() - t0:.0f}s")


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--mode", choices=["text", "audio"], required=True)
  ap.add_argument("--repo", default=REPO)
  ap.add_argument("--languages", nargs="+", required=True)
  ap.add_argument("--data-files", help="local parquet glob instead of the hub (testing)")
  ap.add_argument("--col", nargs="*", default=[], metavar="ROLE=COLUMN", help="override a guessed column")
  ap.add_argument("--max-hours", type=float, default=0, help="audio mode: stop each language after this much audio")
  ap.add_argument("--max-rows", type=int, default=0)
  ap.add_argument("--out", default="data/eda")
  ap.add_argument("--overwrite", action="store_true")
  args = ap.parse_args()
  if args.mode == "audio" and not (args.max_hours or args.max_rows):
    ap.error("audio mode downloads full audio: set --max-hours or --max-rows")

  out_dir = Path(args.out) / args.mode
  out_dir.mkdir(parents=True, exist_ok=True)
  for lang in args.languages:
    if (out_dir / f"{lang}.parquet").exists() and not args.overwrite:
      print(f"{lang}: already collected, skipping")
      continue
    collect_language(args, lang, out_dir)


if __name__ == "__main__":
  main()