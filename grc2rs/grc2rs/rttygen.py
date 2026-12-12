"""RTTY test signals: an ITA2 encoder and a continuous-phase tone keyer, written apart from the receivers."""

from __future__ import annotations

import numpy as np

_L = {c: i for i, c in enumerate("~E\nA SIU\rDRJNFCKTZLWHYPQOBG~MXV~") if c != "~"}
_F = {c: i for i, c in enumerate("~3\n- ~87\r$4',!:(5\")2#6019?&~./;~") if c != "~"}


def codes(text: str) -> list[int]:
    out, figs = [31, 31], False
    for ch in text.upper():
        if ch in _L and ch in _F and ch not in _L.keys() - _F.keys():
            out.append(_L[ch])
            if ch == " ":
                figs = False  # the receiver unshifts on space: shift again after it
            continue
        want = ch in _F
        if want != figs:
            out.append(27 if want else 31)
            figs = want
        out.append((_F if want else _L)[ch])
    return out


def signal(text: str, rate: float, baud=45.45, mark=2125.0, space=2295.0, amp=0.3, lead_s=0.5, tail_s=0.5,
           snr_db: float | None = None, seed=1, stop=1.5) -> np.ndarray:
    """`snr_db`: signal power over white noise's in 2.5 kHz, as amateurs quote it (None: no noise)."""
    runs = [(1, lead_s * baud)]
    for c in codes(text):
        runs += [(0, 1.0)] + [((c >> k) & 1, 1.0) for k in range(5)] + [(1, stop)]
    runs.append((1, tail_s * baud))
    ends = np.cumsum([d for _, d in runs]) / baud * rate
    n = int(ends[-1])
    level = np.array([b for b, _ in runs])[np.minimum(np.searchsorted(ends, np.arange(n), side="right"), len(runs) - 1)]
    x = amp * np.sin(2 * np.pi * np.cumsum(np.where(level, mark, space)) / rate)
    if snr_db is not None:
        var = amp**2 / 2 / 10 ** (snr_db / 10) * (rate / 2) / 2500
        x = x + np.random.default_rng(seed).normal(0, np.sqrt(var), n)
    return x.astype(np.float32)
