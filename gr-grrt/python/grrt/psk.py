"""PSK31 (BPSK, Varicode) receiver for a signal's I and Q: the same steps as the radio's (runtime/src/psk.rs, PskCore).

Plain Python and numpy, no GNU Radio. All arithmetic is in single precision in the radio's order, so both give the
same text from the same samples.
"""

import numpy as np

F = np.float32

# Varicode from space to ~.
_VARICODE = """
1 111111111 101011111 111110101 111011011 1011010101 1010111011 101111111 11111011 11110111 101101111 111011111
1110101 110101 1010111 110101111 10110111 10111101 11101101 11111111 101110111 101011011 101101011 110101101
110101011 110110111 11110101 110111101 111101101 1010101 111010111 1010101111 1010111101 1111101 11101011 10101101
10110101 1110111 11011011 11111101 101010101 1111111 111111101 101111101 11010111 10111011 11011101 10101011
11010101 111011101 10101111 1101111 1101101 101010111 110110101 101011101 101110101 101111011 1010101101 111110111
111101111 111111011 1010111111 101101101 1011011111 1011 1011111 101111 101101 11 111101 1011011 101011 1101
111101011 10111111 11011 111011 1111 111 111111 110111111 10101 10111 101 110111 1111011 1101011 11011111 1011101
111010101 1010110111 110111011 1010110101 1011010111""".split()
TABLE = {int(c, 2): chr(32 + i) for i, c in enumerate(_VARICODE)}
TABLE[0b11101] = TABLE[0b11111] = "\n"  # line feed, carriage return
BINS = 65
MID = BINS // 2
TURN = F(4294967296.0)
_PI = F(np.pi)
_C = [F(-1.0 / 6.0), F(1.0 / 120.0), F(-1.0 / 5040.0), F(1.0 / 362880.0), F(1.0 / 39916800.0)]


def _i32(v):
    return (int(v) + 2**31) % 2**32 - 2**31


def _sin(p):
    """The radio's sine of a fixed-point phase (runtime/src/blocks.rs, sin_phase)."""
    if not -(2**30) <= p <= 2**30:
        p = _i32(-(2**31) - p)
    x = F(p) * (_PI / F(2147483648.0))
    z = x * x
    return x + x * z * (_C[0] + z * (_C[1] + z * (_C[2] + z * (_C[3] - z * _C[4]))))


def _unit(p):
    return _sin(_i32(p + 2**30)), _sin(p)


class PskReceiver:
    def __init__(self, samp_rate=500.0, baud=31.25, quality=0.5):
        self.sps = int(samp_rate / baud)
        if self.sps != samp_rate / baud or not 8 <= self.sps <= 16:
            raise ValueError("needs a whole number of samples a bit, 8 to 16")
        self.need = F(quality)
        s = F(self.sps)
        n = 2 * self.sps
        u = (np.arange(n).astype(F) + F(0.5) - s) / (F(0.8) * s)  # a smooth bump, 1.6 bits long
        v = F(1) - u * u
        self.taps = np.where(v > 0, v * v / s, F(0)).astype(F)
        self.hi, self.hq = np.zeros(n, F), np.zeros(n, F)
        self.re, self.im, self.pw = np.zeros(BINS, F), np.zeros(BINS, F), np.zeros(BINS, F)
        # each line's turn a sample, made as the radio does
        step = F(0.08) * TURN / s
        dc, ds = _unit(_i32(step))
        c, d = _unit(_i32(F(-MID) * step))
        lc, ls = [], []
        for _ in range(BINS):
            lc.append(c)
            ls.append(d)
            c, d = c * dc - d * ds, c * ds + d * dc
        self.lc, self.ls = np.array(lc, F), np.array(ls, F)
        self.step = TURN / s
        self.places = [_unit(_i32(F(k) * self.step)) for k in range(self.sps)]
        self.locked, self.lined = False, True
        self.pos = self.n = self.mid = self.since = self.phase = 0
        self.level, self.freq, self.tc, self.ts, self.q = F(0), F(0), F(0), F(0), F(0)
        self.last = (F(0), F(0))
        self.far = self.quiet = self.bits = self.nbits = 0
        self.plain = F(0)

    def feed(self, i, q):
        out = []
        for a, b in zip(i, q):
            a, b = F(a), F(b)
            p = a * a + b * b
            if p < F(1e12):
                self._sample(a, b, p, out)
            else:
                self._sample(F(0), F(0), F(0), out)
        return "".join(out)

    def _sample(self, a, b, p, out):
        s = F(self.sps)
        self.level += (p - self.level) / (F(8) * s)
        sr = si = F(0)
        if self.level > F(1e-20):
            sr, si = (a * a - b * b) / self.level, F(2) * a * b / self.level
        keep, slow = F(1) - F(1) / (F(4) * s), F(1) / (F(16) * s)
        r = (self.re * self.lc - self.im * self.ls) * keep + sr
        i = (self.re * self.ls + self.im * self.lc) * keep + si
        self.re, self.im = r, i
        self.pw += (r * r + i * i - self.pw) * slow

        self.phase = _i32(self.phase - int(self.freq))
        c, d = _unit(self.phase)
        self.hi[self.pos], self.hq[self.pos] = a * c - b * d, a * d + b * c
        self.pos = (self.pos + 1) % len(self.hi)
        # the oldest first, summed in order
        yr = np.cumsum(self.taps * np.roll(self.hi, -self.pos), dtype=F)[-1]
        yi = np.cumsum(self.taps * np.roll(self.hq, -self.pos), dtype=F)[-1]

        e = yr * yr + yi * yi
        c, d = self.places[self.n]
        k = F(1) / (F(40) * s)
        self.tc += (e * c - self.tc) * k
        self.ts += (e * d - self.ts) * k
        self.since = min(self.since + 1, 60000)
        if self.n == self.mid and self.since > self.sps // 2:
            self.since = 0
            self._bit((yr, yi), out)
            self._middle()
        self.n = (self.n + 1) % self.sps

    def _middle(self):
        v = [self.tc * c + self.ts * d for c, d in self.places]
        best = v.index(max(v))
        if not self.locked:
            self.mid = best
        elif best != self.mid:
            ahead = (best - self.mid) % self.sps
            self.mid = (self.mid + (1 if ahead <= self.sps // 2 else -1)) % self.sps

    def _bit(self, y, out):
        p, self.last = self.last, y
        zr, zi = y[0] * p[0] + y[1] * p[1], y[1] * p[0] - y[0] * p[1]
        m = np.sqrt(zr * zr + zi * zi)
        zr, zi = (zr / m, zi / m) if m > F(1e-20) else (F(0), F(0))
        plain = zr * zr - zi * zi
        self.q += (plain - self.q) / F(24)
        err = zi if zr > 0 else -zi
        per = TURN / (F(2 * np.pi) * F(self.sps))
        self.freq += err * per * F(0.05)

        found = self._peak() * F(0.04) * TURN / F(self.sps)
        off = abs((found - self.freq) * F(self.sps) / TURN)
        if self.locked:
            self.quiet = 0
            self.far = self.far + 1 if off > F(0.25) else 0
            if self.q < self.need * F(0.6) or self.far > 32:
                self.locked, self.far, self.q = False, 0, F(0)
        else:
            if off > F(0.1):
                self.freq, self.q = found, F(0)
            self.quiet = min(self.quiet + 1, 200)
            self.locked = bool(self.q > self.need)
            if self.locked and self.quiet > 24 and not self.lined:
                out.append("\n")  # another sender, or the same one later
                self.lined = True

        b = int(zr > 0)
        self.bits = (0x8000 | (self.bits << 1 & 2) | b) if self.bits & 0xF000 else self.bits << 1 | b
        self.nbits = min(self.nbits + 1, 100)
        self.plain += plain
        if self.bits & 3 == 0:
            code, good = self.bits >> 2, self.plain > self.need * F(0.6) * F(self.nbits)
            self.bits, self.nbits, self.plain = 0, 0, F(0)
            c = TABLE.get(code)
            if self.locked and good and c:
                if c != "\n" or not self.lined:
                    out.append(c)
                self.lined = c == "\n"

    def _peak(self):
        pw = self.pw
        k = 1 + int(np.argmax(pw[1 : BINS - 1]))
        a, b, c = pw[k - 1], pw[k], pw[k + 1]
        d = a - F(2) * b + c
        x = F(k) - F(MID)
        if d < 0 and b >= a and b >= c:
            x += F(0.5) * (a - c) / d
        return x
