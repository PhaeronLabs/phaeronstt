from __future__ import annotations

from datasets import load_dataset, Audio

ROLES = {
  # role: substrings searched in lower-cased column names, in priority order
  "audio": ["audio"],
  "text": ["transcript", "transcription", "sentence", "text"],
  "language": ["language", "lang"],
  "speaker": ["speaker", "userid", "user_id", "spk"],
  "gender": ["gender", "sex"],
  "state": ["state"],
  "district": ["district"],
  "duration": ["duration"],
}

def guess_columns(names: list[str], overrides: dict[str, str]) -> dict[str, str]:
  mapping, used = {}, set(overrides.values())
  for role, keys in ROLES.items():
    if role in overrides:
      mapping[role] = overrides[role]
      continue
    for key in keys:
      hit = next((n for n in names if key in n.lower() and n not in used), None)
      if hit:
        mapping[role] = hit
        used.add(hit)
        break
  return mapping