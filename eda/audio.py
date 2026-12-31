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

