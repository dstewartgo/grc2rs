"""Morse test signals: PARIS timing, optionally a hand's irregular one, keyed with soft edges."""

from __future__ import annotations

import numpy as np

_T = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,?/=+-",
              ".- -... -.-. -.. . ..-. --. .... .. .--- -.- .-.. -- -. --- .--. --.- .-. ... - ..- ...- .-- -..- -.-- --.. "
              "----- .---- ..--- ...-- ....- ..... -.... --... ---.. ----. .-.-.- --..-- ..--.. -..-. -...- .-.-. -....-".split()))


def signal(text: str, rate: float, wpm=18.0, tone=700.0, amp=0.3, lead_s=0.7, tail_s=1.0, snr_db: float | None = None,
           hand=0.0, fade=0.0, weight=3.0, seed=1) -> np.ndarray:
    """`snr_db`: key-down power over white noise's in 2.5 kHz. `hand`: each length's random error (a fraction of it).
    `fade`: slow fading, this fraction of the amplitude, 0.3 Hz. `weight`: a dash's length in dots."""
    rng = np.random.default_rng(seed)
    dot = 1.2 / wpm
    runs = [(0, lead_s)]
    for word in text.upper().split():
        for ch in word:
            for e in _T[ch]:
                runs += [(1, dot * (weight if e == "-" else 1)), (0, dot)]
            runs[-1] = (0, 3 * dot)
        runs[-1] = (0, 7 * dot)
    runs.append((0, tail_s))
    d = np.array([s for _, s in runs]) * np.clip(1 + hand * rng.normal(size=len(runs)), 0.4, 2)
    ends = np.cumsum(d) * rate
    n = int(ends[-1])
    key = np.array([b for b, _ in runs], float)[np.minimum(np.searchsorted(ends, np.arange(n), side="right"), len(runs) - 1)]
    w = np.hanning(int(0.008 * rate))
    key = np.convolve(key, w / w.sum(), "same")
    t = np.arange(n) / rate
    x = amp * key * (1 - fade * 0.5 * (1 + np.sin(2 * np.pi * 0.3 * t))) * np.sin(2 * np.pi * tone * t)
    if snr_db is not None:
        x = x + rng.normal(0, np.sqrt(amp**2 / 2 / 10 ** (snr_db / 10) * (rate / 2) / 2500), n)
    return x.astype(np.float32)
