from __future__ import annotations

import re
import unicodedata
from collections import Counter
from functools import lru_cache


TAG_RE = re.compile(r"\[[^\[\]]*\]|<[^<>]*>")
ZERO_WIDTH = {"\u200c", "\u200d", "\u200b", "\ufeff"}

LATIN, MIXED, UNKNOWN = "LATIN", "MIXED", "UNKNOWN"
NON_NATIVE = (LATIN, MIXED)


@lru_cache(maxsize=None)
def char_script(char: str) -> str | None:
  """Script name for letters and combining marks; None for everything else."""
  if not unicodedata.category(char).startswith(("L", "M")):
    return None
  name = unicodedata.name(char, "")
  if not name:
    return UNKNOWN
  first = name.split(" ")[0]
  return {"OL": "OL_CHIKI", "MEETEI": "MEETEI_MAYEK", "CJK": "CJK"}.get(first, first)


def word_script(word: str) -> str | None:
  scripts = {s for s in map(char_script, word) if s}
  if not scripts:
    return None
  return scripts.pop() if len(scripts) == 1 else MIXED


def analyze(text: str) -> dict:
  """Per-utterance transcript statistics (flat, parquet-friendly)."""
  tags = TAG_RE.findall(text)
  body = TAG_RE.sub(" ", text)
  words = body.split()
  scripts = Counter(s for s in map(word_script, words) if s)
  native = [(s, n) for s, n in scripts.most_common() if s not in NON_NATIVE]
  letters = [c for c in body if char_script(c)]
  return {
    "n_chars": len(letters),  # letters + marks only: a lower bound on CTC targets
    "n_words": len(words),
    "n_tags": len(tags),
    "n_latin_words": scripts.get(LATIN, 0),
    "n_mixed_script_words": scripts.get(MIXED, 0),
    "n_native_words": sum(n for _, n in native),
    "dominant_script": native[0][0] if native else (LATIN if scripts.get(LATIN) else "NONE"),
    "n_scripts": len(scripts),
    "has_digits": any(c.isdigit() for c in body),
    "has_zero_width": any(c in ZERO_WIDTH for c in text),
    "nfc_changes": unicodedata.normalize("NFC", text) != text,
    "is_empty": not letters,
  }


def update_counters(text: str, counters: dict[str, Counter]) -> None:
  """Corpus-level inventories, accumulated per language."""
  counters["tags"].update(TAG_RE.findall(text))
  body = TAG_RE.sub(" ", text)
  counters["chars"].update(c for c in body if not c.isspace())
  for w in body.split():
    script = word_script(w)
    if script == LATIN:
      counters["latin_words"][w.lower().strip(".,?!'\"-–")] += 1
    elif script == MIXED:
      counters["mixed_words"][w] += 1