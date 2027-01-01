from __future__ import annotations

import os
import sys
import argparse
import json
from dotenv import load_dotenv
from collections import defaultdict
from itertools import islice
from pathlib import Path

from datasets import get_dataset_config_names
from huggingface_hub import HfApi

from src.eda.source import guess_columns, open_language, schema

load_dotenv()

REPO = str(os.getenv("HF_REPO"))

def repo_sizes(repo: str) -> dict[str, float]:
  sizes = defaultdict(int)
  for entry in HfApi().list_repo_tree(repo, repo_type="dataset", recursive=True):
    if getattr(entry, "size", None):
      sizes[entry.path.split("/")[0]] += entry.size # type: ignore
  return {k: round(v / 1e9, 2) for k, v in sorted(sizes.items(), key=lambda kv: -kv[1])}

def main() -> None:
  sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore
  ap = argparse.ArgumentParser()
  ap.add_argument("--repo", default=REPO)
  ap.add_argument("--languages", nargs="*", default=["Kannada", "Hindi"])
  ap.add_argument("--rows", type=int, default=3)
  ap.add_argument("--data-files", help="local parquet glob instead of the hub (testing)")
  ap.add_argument("--out", default="data/eda/probe.json")
  args = ap.parse_args()

  result = {"repo": args.repo, "languages": {}}
  if not args.data_files:
    result["configs"] = get_dataset_config_names(args.repo, token=True)
    print(f"{len(result['configs'])} configs: {', '.join(result['configs'])}\n")
    try:
      result["size_gb_by_folder"] = repo_sizes(args.repo)
      print("size (GB) by top-level folder:", json.dumps(result["size_gb_by_folder"], indent=1)[:3000], "\n")
    except Exception as e:  # listing is informative only
      print(f"could not list repo files: {e}\n")

  for lang in args.languages:
    cols = schema(args.repo, lang, args.data_files)
    roles = guess_columns(list(cols), {})
    examples = []
    for split, ds in open_language(args.repo, lang, args.data_files):
      for row in islice(ds, args.rows):
        examples.append({"split": split, **{k: v for k, v in row.items() if k != roles.get("audio")}})
      break
    result["languages"][lang] = {"schema": cols, "guessed_roles": roles, "examples": examples}

    print(f"== {lang} ==")
    for name, typ in cols.items():
      role = next((r for r, c in roles.items() if c == name), "")
      print(f"  {name:<28} {role:<10} {typ[:90]}")
    for ex in examples:
      print("  example:", json.dumps(ex, ensure_ascii=False, default=str)[:400])
    missing = [r for r in ("audio", "text", "speaker") if r not in roles]
    if missing:
      print(f"  !! no column guessed for {missing}: pass --col ROLE=COLUMN to eda_collect.py")
    print()

  out = Path(args.out)
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
  print(f"saved {out}")

if __name__ == "__main__":
  main()