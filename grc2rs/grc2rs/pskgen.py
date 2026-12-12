"""PSK31 test signals: Varicode, differential BPSK (0 a reversal), cosine-shaped reversals."""

from __future__ import annotations

import numpy as np

# Varicode from space to ~, then line feed and carriage return.
VARICODE = dict(zip([*range(32, 127), 10, 13], """
1 111111111 101011111 111110101 111011011 1011010101 1010111011 101111111 11111011 11110111 101101111 111011111
1110101 110101 1010111 110101111 10110111 10111101 11101101 11111111 101110111 101011011 101101011 110101101
110101011 110110111 11110101 110111101 111101101 1010101 111010111 1010101111 1010111101 1111101 11101011 10101101
10110101 1110111 11011011 11111101 101010101 1111111 111111101 101111101 11010111 10111011 11011101 10101011
11010101 111011101 10101111 1101111 1101101 101010111 110110101 101011101 101110101 101111011 1010101101 111110111
111101111 111111011 1010111111 101101101 1011011111 1011 1011111 101111 101101 11 111101 1011011 101011 1101
111101011 10111111 11011 111011 1111 111 111111 110111111 10101 10111 101 110111 1111011 1101011 11011111 1011101
111010101 1010110111 110111011 1010110101 1011010111 11101 11111""".split()))


def signal(text: str, rate: float, baud=31.25, tone=1000.0, amp=0.3, lead=64, tail=32, lead_s=0.5, tail_s=1.0,
           snr_db: float | None = None, drift=0.0, clock=0.0, seed=1) -> np.ndarray:
    """`lead` reversals before the text and `tail` bits of steady carrier after it, with silence outside those.
    `snr_db`: the carrier's power over white noise's in 2.5 kHz. `drift`: Hz a second. `clock`: the sender's error,
    parts per million."""
    rng = np.random.default_rng(seed)
    bits = "0" * lead + "".join(VARICODE[ord(c)] + "00" for c in text) + "1" * tail
    a = np.concatenate([[1], np.cumprod([1 if b == "1" else -1 for b in bits])]).astype(float)
    n0, n1 = int(lead_s * rate), int(tail_s * rate)
    sps = rate / (baud * (1 + clock * 1e-6))
    u = np.arange(int((len(a) - 1) * sps)) / sps
    k = u.astype(int)
    s = np.sin(np.pi / 2 * (u - k)) ** 2
    env = np.concatenate([np.zeros(n0), a[k] * (1 - s) + a[k + 1] * s, np.zeros(n1)])
    t = np.arange(len(env)) / rate
    x = amp * env * np.sin(2 * np.pi * (tone * t + drift * t * t / 2) + 0.7)
    if snr_db is not None:
        x = x + rng.normal(0, np.sqrt(amp**2 / 2 / 10 ** (snr_db / 10) * (rate / 2) / 2500), len(x))
    return x.astype(np.float32)
