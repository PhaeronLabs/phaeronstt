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

