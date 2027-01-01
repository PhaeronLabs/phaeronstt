import os
import argparse
import json
import time
from dotenv import load_dotenv
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from src.eda import audio, text
from src.eda.source import guess_columns, open_language, schema

load_dotenv()

REPO = os.getenv("HF_REPO")
TOP_K = 3000

def parse_overrides(pairs: list[str]) -> dict[str, str]:
  return dict(p.split("=", 1) for p in pairs)

def collect_language(args, lang: str, out_dir: Path) -> None:
  cols = schema(args.repo, lang, args.data_files)
  roles = guess_columns(list(cols), parse_overrides(args.col))
  if "text" not in roles or (args.mode == "audio" and "audio" not in roles):
    raise SystemExit(f"{lang}: could not find columns {roles}; pass --col ROLE=COLUMN")
  meta_cols = [c for c in cols if c != roles.get("audio")]
  projection = meta_cols if args.mode == "text" else None

  rows, counters = [], defaultdict(Counter)
  hours, t0, errors, done = 0.0, time.time(), 0, False

  for split, ds in open_language(args.repo, lang, args.data_files, projection):
    if done:
      break
    for ex in ds:
      text = ex.get(roles["text"]) or ""
      row = {"language": lang, "split": split}
      row.update({c: ex[c] for c in meta_cols if isinstance(ex.get(c), (str, int, float, bool)) or ex.get(c) is None})
      row["text"] = text
      row.update(text.analyze(text))  # type: ignore
      if args.mode == "text":
        text.update_counters(text, counters)  # type: ignore
      else:
        try:
          x, sr, channels = audio.decode(ex[roles["audio"]]["bytes"])
          row.update(audio.analyse(x, sr), channels=channels) # type: ignore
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