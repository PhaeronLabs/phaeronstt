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

def open_language(repo: str | None, language: str, data_files: str | None, columns: list[str] | None = None):
  kwargs: dict = {"streaming": True}
  if columns is not None:
    kwargs["columns"] = columns  # parquet column projection: audio bytes are never fetched
  if data_files:  # e.g. "local/{language}/*.parquet"
    dsd = load_dataset("parquet", data_files={"train": data_files.format(language=language)}, **kwargs)
  else:
    dsd = load_dataset(repo, language, token=True, **kwargs)  # type: ignore
  for split, ds in dsd.items():
    for name, feat in (ds.features or {}).items():
      if isinstance(feat, Audio):
        ds = ds.cast_column(name, Audio(decode=False))
    yield split, ds

def schema(repo: str | None, language: str, data_files: str | None) -> dict[str, str]:
  for _, ds in open_language(repo, language, data_files):
    if ds.features is None:
      row = next(iter(ds))
      return {k: type(v).__name__ for k, v in row.items()}
    return {k: repr(v) for k, v in ds.features.items()}
  return {}