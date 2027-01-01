import io
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from src.eda import audio as audio_stats
from src.eda.source import guess_columns
from src.eda.text import analyze, char_script, word_script

ROOT = Path(__file__).resolve().parents[1]


def test_scripts_and_code_switching():
  assert char_script("ಕ") == "KANNADA" and char_script("क") == "DEVANAGARI" and char_script("a") == "LATIN"
  assert char_script("್") == "KANNADA"
  assert word_script("ನಾಳೆ") == "KANNADA" and word_script("morning") == "LATIN"
  assert word_script("appointmentಗೆ") == "MIXED"
  r = analyze("ನಾಳೆ morning appointment ಬೇಕು <PAUSE> [inaudible]")
  assert (r["n_latin_words"], r["n_native_words"], r["n_tags"], r["n_words"]) == (2, 2, 2, 4)
  assert r["dominant_script"] == "KANNADA" and r["n_scripts"] == 2


def test_unicode_hygiene_flags():
  assert analyze("\u0958")["nfc_changes"] and not analyze("\u0915\u093c")["nfc_changes"]
  assert analyze("ಕನ್\u200dನಡ")["has_zero_width"]
  assert analyze("<PAUSE> [unintelligible]")["is_empty"]
  assert analyze("ಐದು 5")["has_digits"]


def test_column_guessing_and_overrides():
  names = ["audio", "transcription", "language", "speakerID", "gender", "state", "district", "pincode"]
  roles = guess_columns(names, {})
  assert roles["text"] == "transcription" and roles["speaker"] == "speakerID" and "duration" not in roles
  assert guess_columns(names, {"speaker": "pincode"})["speaker"] == "pincode"


def test_audio_stats_on_tone_with_silence():
  sr = 16000
  t = np.arange(sr * 2) / sr
  x = np.concatenate([np.zeros(sr // 2), 0.3 * np.sin(2 * np.pi * 440 * t), np.zeros(sr)]).astype(np.float32)
  s = audio_stats.analyze(x, sr)
  assert s["duration_s"] == pytest.approx(3.5)
  assert s["lead_silence_s"] == pytest.approx(0.5, abs=0.03)
  assert s["trail_silence_s"] == pytest.approx(1.0, abs=0.03)
  assert s["bandwidth99_hz"] < 1000 and s["clip_frac"] == 0


# --- end to end ---------------------------------------------------------------

LANGS = {
    "Kannada": ["ನಾಳೆ morning appointment ಬೇಕು", "ನಮ್ಮ ಊರಿನಲ್ಲಿ ಮಳೆ ಜಾಸ್ತಿ <PAUSE> ಆಗುತ್ತೆ",
                "ಈ photo ದಲ್ಲಿ ಒಂದು bus ಇದೆ [inaudible]"],
    "Hindi": ["कल सुबह meeting है", "यह तस्वीर में एक पेड़ है", "मुझे [unintelligible] नहीं पता"],
}


def wav_bytes(seconds: float, sr: int = 16000, seed: int = 0) -> bytes:
  rng = np.random.default_rng(seed)
  x = (0.1 * rng.standard_normal(int(seconds * sr))).astype(np.float32)
  buf = io.BytesIO()
  sf.write(buf, x, sr, format="WAV", subtype="PCM_16")
  return buf.getvalue()


@pytest.fixture(scope="module")
def fake_vaani(tmp_path_factory):
  from datasets import Audio, Dataset

  root = tmp_path_factory.mktemp("vaani")
  for lang, texts in LANGS.items():
    n = 30
    ds = Dataset.from_dict({
      "audio": [{"bytes": wav_bytes(2 + i % 7, seed=i), "path": f"{i}.wav"} for i in range(n)],
      "transcription": [texts[i % len(texts)] for i in range(n)],
      "language": [lang] * n,
      "speakerID": [f"{lang[:2]}{i % 6}" for i in range(n)],
      "gender": ["Female" if i % 2 else "Male" for i in range(n)],
      "state": ["Karnataka"] * n,
      "district": [["Bangalore", "Mysore"][i % 2] for i in range(n)],
    }).cast_column("audio", Audio(sampling_rate=16000))
    (root / lang).mkdir()
    ds.to_parquet(str(root / lang / "part-0.parquet"))
  return root


def run(module, *args):
  proc = subprocess.run([sys.executable, "-m", module, *args], cwd=ROOT,
    capture_output=True, text=True, encoding="utf-8")
  assert proc.returncode == 0, proc.stderr[-3000:]
  return proc.stdout


def test_pipeline_end_to_end(fake_vaani, tmp_path):
  files = str(fake_vaani / "{language}" / "*.parquet")
  data, out = tmp_path / "eda", tmp_path / "report"

  probe = run("scripts.eda_probe", "--data-files", files, "--languages", "Kannada", "--out", str(data / "probe.json"))
  assert "speakerID" in probe and "transcription" in probe

  run("scripts.eda_collect", "--mode", "text", "--data-files", files, "--languages", *LANGS, "--out", str(data))
  run("scripts.eda_collect", "--mode", "audio", "--data-files", files, "--languages", *LANGS,
      "--max-rows", "12", "--out", str(data))
  assert "skipping" in run("scripts.eda_collect", "--mode", "text", "--data-files", files,
                           "--languages", "Kannada", "--out", str(data))

  text = pd.read_parquet(data / "text" / "Kannada.parquet")
  assert len(text) == 30 and "audio" not in text.columns
  assert len(pd.read_parquet(data / "audio" / "Hindi.parquet")) == 12

  run("scripts.eda_report", "--data", str(data), "--out", str(out))
  report = (out / "report.md").read_text(encoding="utf-8")
  for heading in ["1. Coverage", "2. Durations", "3. Code-switching", "4. Transcript conventions",
                  "5. Character inventory", "6. Speaking rate", "8. Audio quality", "Random transcripts"]:
    assert heading in report, heading
  assert "morning" in report and "<PAUSE>" in report
  assert (out / "figures" / "durations.png").exists() and (out / "summary.csv").exists()