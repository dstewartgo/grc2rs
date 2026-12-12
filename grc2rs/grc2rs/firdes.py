# SPDX-License-Identifier: GPL-3.0-or-later
"""GNU Radio-compatible filter design, evaluated at compile time.

These mirror gr::filter::firdes and gr::fft::window (GNU Radio 3.10) so that a
.grc expression such as ``firdes.low_pass(1, samp_rate, 3000, 500)`` yields
the same taps here as it does inside GNU Radio. The generated firmware embeds
the resulting taps as constants; nothing here runs on the radio.

The method closely follows GNU Radio's firdes and window (Copyright Free Software
Foundation, Inc., GPL-3.0-or-later).
"""

from __future__ import annotations

import math
from enum import IntEnum


class WinType(IntEnum):
    # Values match gr::fft::window::win_type
    WIN_HAMMING = 0
    WIN_HANN = 1
    WIN_BLACKMAN = 2
    WIN_RECTANGULAR = 3
    WIN_KAISER = 4
    WIN_BLACKMAN_hARRIS = 5
    WIN_BARTLETT = 6
    WIN_FLATTOP = 7
    WIN_NUTTALL = 8
    WIN_NUTTALL_CFD = 9
    WIN_WELCH = 10
    WIN_PARZEN = 11
    WIN_EXPONENTIAL = 12
    WIN_RIEMANN = 13
    WIN_GAUSSIAN = 14
    WIN_TUKEY = 15


def _izero(x: float) -> float:
    eps = 1e-21
    ans = 1.0
    u = 1.0
    halfx = x / 2.0
    n = 1
    while True:
        temp = halfx / n
        n += 1
        temp *= temp
        u *= temp
        ans += u
        if u < eps * ans:
            return ans


def _cos_window(ntaps: int, c0: float, c1: float, c2: float = 0.0, c3: float = 0.0) -> list[float]:
    m = ntaps - 1
    return [
        c0
        - c1 * math.cos(2 * math.pi * n / m)
        + c2 * math.cos(4 * math.pi * n / m)
        - c3 * math.cos(6 * math.pi * n / m)
        for n in range(ntaps)
    ]


def build_window(wtype: int, ntaps: int, beta: float = 6.76) -> list[float]:
    wtype = WinType(int(wtype))
    if ntaps == 1:
        return [1.0]
    if wtype == WinType.WIN_HAMMING:
        return _cos_window(ntaps, 0.54, 0.46)
    if wtype == WinType.WIN_HANN:
        return _cos_window(ntaps, 0.5, 0.5)
    if wtype == WinType.WIN_BLACKMAN:
        return _cos_window(ntaps, 0.42, 0.5, 0.08)
    if wtype == WinType.WIN_BLACKMAN_hARRIS:
        return _cos_window(ntaps, 0.35875, 0.48829, 0.14128, 0.01168)
    if wtype == WinType.WIN_NUTTALL:
        return _cos_window(ntaps, 0.3635819, 0.4891775, 0.1365995, 0.0106411)
    if wtype == WinType.WIN_RECTANGULAR:
        return [1.0] * ntaps
    if wtype == WinType.WIN_KAISER:
        ibeta = 1.0 / _izero(beta)
        inm1 = 1.0 / (ntaps - 1)
        out = []
        for i in range(ntaps):
            temp = 2 * i * inm1 - 1
            out.append(_izero(beta * math.sqrt(1.0 - temp * temp)) * ibeta)
        return out
    raise NotImplementedError(f"window {wtype.name} is not supported yet")


def max_attenuation(wtype: int, beta: float = 6.76) -> float:
    wtype = WinType(int(wtype))
    table = {
        WinType.WIN_HAMMING: 53.0,
        WinType.WIN_HANN: 44.0,
        WinType.WIN_BLACKMAN: 74.0,
        WinType.WIN_RECTANGULAR: 21.0,
        WinType.WIN_BLACKMAN_hARRIS: 92.0,
        WinType.WIN_NUTTALL: 114.0,
    }
    if wtype == WinType.WIN_KAISER:
        return beta / 0.1102 + 8.7
    if wtype in table:
        return table[wtype]
    raise NotImplementedError(f"window {wtype.name} is not supported yet")


def _compute_ntaps(sampling_freq: float, transition_width: float, wtype: int, beta: float) -> int:
    a = max_attenuation(wtype, beta)
    ntaps = int(a * sampling_freq / (22.0 * transition_width))
    if (ntaps & 1) == 0:
        ntaps += 1
    return ntaps


def _sanity(sampling_freq: float, *edges: float) -> None:
    if sampling_freq <= 0:
        raise ValueError("firdes: sampling_freq must be > 0")
    for e in edges:
        if e <= 0 or e > sampling_freq / 2:
            raise ValueError("firdes: cutoff must be > 0 and <= sampling_freq / 2")


class firdes:  # noqa: N801 - mirrors the GNU Radio name used in .grc expressions
    """Subset of gr::filter::firdes. Methods are static, as in GNU Radio."""

    @staticmethod
    def window(wtype: int, ntaps: int, beta: float) -> list[float]:
        return build_window(wtype, ntaps, beta)

    @staticmethod
    def low_pass(gain, sampling_freq, cutoff_freq, transition_width,
                 window=WinType.WIN_HAMMING, beta=6.76) -> list[float]:
        _sanity(sampling_freq, cutoff_freq)
        if transition_width <= 0:
            raise ValueError("firdes: transition_width must be > 0")
        ntaps = _compute_ntaps(sampling_freq, transition_width, window, beta)
        w = build_window(window, ntaps, beta)
        m = (ntaps - 1) // 2
        fw_t0 = 2 * math.pi * cutoff_freq / sampling_freq
        taps = [0.0] * ntaps
        for n in range(-m, m + 1):
            if n == 0:
                taps[n + m] = fw_t0 / math.pi * w[n + m]
            else:
                taps[n + m] = math.sin(n * fw_t0) / (n * math.pi) * w[n + m]
        fmax = taps[m] + 2 * sum(taps[n + m] for n in range(1, m + 1))
        g = gain / fmax
        return [t * g for t in taps]

    @staticmethod
    def high_pass(gain, sampling_freq, cutoff_freq, transition_width,
                  window=WinType.WIN_HAMMING, beta=6.76) -> list[float]:
        _sanity(sampling_freq, cutoff_freq)
        if transition_width <= 0:
            raise ValueError("firdes: transition_width must be > 0")
        ntaps = _compute_ntaps(sampling_freq, transition_width, window, beta)
        w = build_window(window, ntaps, beta)
        m = (ntaps - 1) // 2
        fw_t0 = 2 * math.pi * cutoff_freq / sampling_freq
        taps = [0.0] * ntaps
        for n in range(-m, m + 1):
            if n == 0:
                taps[n + m] = (1 - fw_t0 / math.pi) * w[n + m]
            else:
                taps[n + m] = -math.sin(n * fw_t0) / (n * math.pi) * w[n + m]
        fmax = taps[m] + 2 * sum(taps[n + m] * math.cos(n * math.pi) for n in range(1, m + 1))
        g = gain / fmax
        return [t * g for t in taps]

    @staticmethod
    def band_pass(gain, sampling_freq, low_cutoff_freq, high_cutoff_freq, transition_width,
                  window=WinType.WIN_HAMMING, beta=6.76) -> list[float]:
        _sanity(sampling_freq, low_cutoff_freq, high_cutoff_freq)
        if low_cutoff_freq >= high_cutoff_freq:
            raise ValueError("firdes: low_cutoff_freq must be < high_cutoff_freq")
        if transition_width <= 0:
            raise ValueError("firdes: transition_width must be > 0")
        ntaps = _compute_ntaps(sampling_freq, transition_width, window, beta)
        w = build_window(window, ntaps, beta)
        m = (ntaps - 1) // 2
        fw_t0 = 2 * math.pi * low_cutoff_freq / sampling_freq
        fw_t1 = 2 * math.pi * high_cutoff_freq / sampling_freq
        taps = [0.0] * ntaps
        for n in range(-m, m + 1):
            if n == 0:
                taps[n + m] = (fw_t1 - fw_t0) / math.pi * w[n + m]
            else:
                taps[n + m] = (math.sin(n * fw_t1) - math.sin(n * fw_t0)) / (n * math.pi) * w[n + m]
        center = 0.5 * (fw_t0 + fw_t1)
        fmax = taps[m] + 2 * sum(taps[n + m] * math.cos(n * center) for n in range(1, m + 1))
        g = gain / fmax
        return [t * g for t in taps]

    @staticmethod
    def band_reject(gain, sampling_freq, low_cutoff_freq, high_cutoff_freq, transition_width,
                    window=WinType.WIN_HAMMING, beta=6.76) -> list[float]:
        _sanity(sampling_freq, low_cutoff_freq, high_cutoff_freq)
        if low_cutoff_freq >= high_cutoff_freq:
            raise ValueError("firdes: low_cutoff_freq must be < high_cutoff_freq")
        if transition_width <= 0:
            raise ValueError("firdes: transition_width must be > 0")
        ntaps = _compute_ntaps(sampling_freq, transition_width, window, beta)
        w = build_window(window, ntaps, beta)
        m = (ntaps - 1) // 2
        fw_t0 = 2 * math.pi * low_cutoff_freq / sampling_freq
        fw_t1 = 2 * math.pi * high_cutoff_freq / sampling_freq
        taps = [0.0] * ntaps
        for n in range(-m, m + 1):
            if n == 0:
                taps[n + m] = 1.0 + ((fw_t0 - fw_t1) / math.pi * w[n + m])
            else:
                taps[n + m] = (math.sin(n * fw_t0) - math.sin(n * fw_t1)) / (n * math.pi) * w[n + m]
        fmax = taps[m] + 2 * sum(taps[n + m] for n in range(1, m + 1))
        g = gain / fmax
        return [t * g for t in taps]


class window:  # noqa: N801 - mirrors gnuradio.fft.window
    """Namespace mirroring gnuradio.fft.window (constants + builders)."""


for _w in WinType:
    setattr(window, _w.name, int(_w))
    setattr(firdes, _w.name, int(_w))  # legacy firdes.WIN_* spelling
window.build = staticmethod(build_window)
window.hamming = staticmethod(lambda ntaps: build_window(WinType.WIN_HAMMING, ntaps))
window.hann = staticmethod(lambda ntaps: build_window(WinType.WIN_HANN, ntaps))
window.blackman = staticmethod(lambda ntaps: build_window(WinType.WIN_BLACKMAN, ntaps))
window.rectangular = staticmethod(lambda ntaps: build_window(WinType.WIN_RECTANGULAR, ntaps))
window.kaiser = staticmethod(lambda ntaps, beta: build_window(WinType.WIN_KAISER, ntaps, beta))


def design_resampler_filter(interpolation: int, decimation: int, fractional_bw: float) -> list[float]:
    """Mirror of the default taps GNU Radio's rational_resampler designs when taps are empty."""
    if fractional_bw >= 0.5 or fractional_bw <= 0:
        raise ValueError("rational_resampler: fractional_bw must be in (0, 0.5)")
    beta = 7.0
    halfband = 0.5
    rate = float(interpolation) / float(decimation)
    if rate >= 1.0:
        trans_width = halfband - fractional_bw
        mid_transition_band = halfband - trans_width / 2.0
    else:
        trans_width = rate * (halfband - fractional_bw)
        mid_transition_band = rate * halfband - trans_width / 2.0
    return firdes.low_pass(interpolation, interpolation, mid_transition_band, trans_width,
                           WinType.WIN_KAISER, beta)
