from __future__ import annotations

import io

import numpy as np
import soundfile as sf

FRAME_S = 0.025
SILENCE_DB = -45.0

def decode(audio_bytes: bytes) -> tuple[np.ndarray, int, int]:
  """Returns (mono float32 samples, sample_rate, original channel count)."""
  x, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
  return x.mean(axis=1), sr, x.shape[1]

def _db(x: np.ndarray) -> np.ndarray:
  return 10 * np.log10(np.maximum(x, 1e-12))

def analyze(x: np.ndarray, sr: int) -> dict:
  n = len(x)
  hop = max(1, int(sr * FRAME_S))
  frames = x[: n - n % hop].reshape(-1, hop) if n >= hop else x[None, :]
  frame_db = _db((frames**2).mean(axis=1))
  voiced = frame_db > SILENCE_DB
  idx = np.flatnonzero(voiced)

  seg = x[: 30 * sr]
  power = np.abs(np.fft.rfft(seg)) ** 2
  freqs = np.fft.rfftfreq(len(seg), 1 / sr)
  total = power.sum() + 1e-12
  cum = np.cumsum(power) / total

  return {
    "duration_s": n / sr,
    "sample_rate": sr,
    "rms_dbfs": float(_db(np.array([(x**2).mean()]))[0]) if n else -120.0,
    "peak": float(np.abs(x).max()) if n else 0.0,
    "clip_frac": float((np.abs(x) >= 0.999).mean()) if n else 0.0,
    "speech_frac": float(voiced.mean()),
    "lead_silence_s": float(idx[0] * FRAME_S) if len(idx) else n / sr,
    "trail_silence_s": float((len(voiced) - 1 - idx[-1]) * FRAME_S) if len(idx) else n / sr,
    # Rough SNR: loud frames vs quiet frames. Only meaningful for comparing utterances.
    "snr_est_db": float(np.percentile(frame_db, 95) - np.percentile(frame_db, 10)),
    "hf_energy_frac": float(power[freqs > 4000].sum() / total),
    "bandwidth99_hz": float(freqs[min(np.searchsorted(cum, 0.99), len(freqs) - 1)]),
  }