"""Morse (CW) receiver for the power of a keyed tone: the same steps as the radio's (runtime/src/cw.rs, CwTextSink).

Plain Python and numpy, no GNU Radio. All arithmetic is in single precision in the radio's order, so both give the
same text from the same samples.
"""

import numpy as np

F = np.float32

# By code: a 1, then 0 for each dot and 1 for each dash. What isn't here prints as _ (a garbled character).
_MORSE = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".", "F": "..-.", "G": "--.", "H": "....", "I": "..",
    "J": ".---", "K": "-.-", "L": ".-..", "M": "--", "N": "-.", "O": "---", "P": ".--.", "Q": "--.-", "R": ".-.",
    "S": "...", "T": "-", "U": "..-", "V": "...-", "W": ".--", "X": "-..-", "Y": "-.--", "Z": "--..",
    "0": "-----", "1": ".----", "2": "..---", "3": "...--", "4": "....-", "5": ".....", "6": "-....", "7": "--...",
    "8": "---..", "9": "----.", ".": ".-.-.-", ",": "--..--", "?": "..--..", "/": "-..-.", "=": "-...-", "+": ".-.-.",
    "-": "-....-", "(": "-.--.", ")": "-.--.-", "'": ".----.", '"': ".-..-.", ":": "---...", "@": ".--.-.",
    "!": "-.-.--", "*": "...-.-",  # * is SK, the end of a contact; + is AR, = is BT, ( is also KN
}


def code(s):
    c = 1
    for e in s:
        c = c * 2 + (e == "-")
    return c


TABLE = {code(s): ch for ch, s in _MORSE.items()}
HOLD = 16
MIN = 8


class CwReceiver:
    def __init__(self, samp_rate, quality=0.75, min_wpm=5.0, max_wpm=45.0):
        fs = float(samp_rate)
        self.need = F(quality)
        self.dot_min, self.dot_max = F(0.8 * 1.2 / max_wpm * fs), F(1.25 * 1.2 / min_wpm * fs)
        self.k_lvl = F(1.0 / (0.04 * fs))  # levels settle in 40 ms
        self.k_decay = F(1.0 / (4.0 * fs))  # the key-down level fades over 4 s of silence
        self.k_q = F(1.0 / (0.6 * fs))
        self.line = int(3.0 * fs)  # this long without a mark: a new line
        self.hi, self.lo, self.q = F(0), F(0), F(0)
        self.raw = self.down = False
        self.len = self.cnt = 0
        self.deb = max(int(self.dot_min / F(3)), 2)
        self.locked, self.dot, self.miss = False, F(0), F(0)
        self.held = []  # (gap before, mark), until the speed is known
        self.gap = 0
        self.code, self.ended, self.spaced, self.lined = 1, True, True, True

    def feed(self, power):
        out = []
        for x in power:
            # the power can come a rounding error below zero in silence (a running sum)
            self._sample(np.sqrt(F(x)) if x > 0 else F(0), out)
        return "".join(out)

    def _sample(self, a, out):
        span = self.hi - self.lo
        mid = self.lo + span * F(0.5)
        lim = mid - span * F(0.1) if self.raw else mid + span * F(0.1)
        self.raw = bool(a > lim)
        if self.raw:
            self.hi += (a - self.hi) * self.k_lvl
        else:
            self.lo += (a - self.lo) * self.k_lvl
            self.hi -= (self.hi - self.lo) * self.k_decay
        soft = F(0)
        if span > 0:
            soft = min(abs(a - mid) / (span * F(0.5)), F(1))
        self.q += (soft - self.q) * self.k_q
        self.len = min(self.len + 1, 60000)
        if self.raw == self.down:
            self.cnt = 0
        else:
            self.cnt += 1
            if self.cnt >= self.deb:  # the key moved `cnt` samples ago
                n = self.len - self.cnt
                self.down, self.len, self.cnt = self.raw, self.cnt, 0
                if self.down:
                    self.gap = n
                else:
                    self._mark(n, out)
        if not self.down:
            n = self.len - self.cnt
            if self.locked:
                self._space(n, out)
                if n > self.line:  # the next one may be another sender: the speed found again, nothing lost
                    self.locked, self.held = False, []
            elif len(self.held) >= 3 and self.dot > 0 and F(n) > self.dot * F(5) and self._as_before():
                self._print_held(out)  # a short reply, at the last speed

    def _mark(self, n, out):
        if not self.locked:
            self.held.append((self.gap, n))
            if self._lock():
                self._print_held(out)
            elif len(self.held) == HOLD:
                self.held.pop(0)
            return
        self._element(n)
        m = F(n)
        dash = m > self.dot * F(2)
        est = m / F(3) if dash else m
        self.miss += (abs(est - self.dot) / self.dot - self.miss) * F(0.15)
        self.dot += (est - self.dot) * F(0.15)
        if self.miss > F(0.3) or self.q < self.need or self.dot < self.dot_min or self.dot > self.dot_max:
            self.locked, self.held, self.deb, self.dot = False, [], max(int(self.dot_min / F(3)), 2), F(0)

    def _print_held(self, out):
        held, self.held = self.held, []
        self.code, self.ended, self.spaced = 1, True, True
        for g, m in held:
            self._space(g, out)
            self._element(m)

    def _as_before(self):
        """Whether the held marks, too few to tell a speed, are Morse at the last one."""
        if self.q < self.need:
            return False
        miss, k = F(0), 0
        for i, (g, m) in enumerate(self.held):
            est = F(m) / F(3) if F(m) > self.dot * F(2) else F(m)
            miss += abs(est - self.dot)
            k += 1
            if i > 0 and F(g) < self.dot * F(2):
                miss += abs(F(g) - self.dot)
                k += 1
        miss = miss / (F(k) * self.dot)
        if miss > F(0.2):
            return False
        self.miss, self.locked = miss, True
        return True

    def _lock(self):
        """Whether the held marks, or the newest MIN or more of them, are Morse at one speed."""
        if self.q < self.need:
            return False
        for i in range(len(self.held) - MIN + 1):
            if self._fits(self.held[i:]):
                # a mark just before, its length off as the levels settled: still the same character's
                while i > 0 and F(self.held[i][0]) < self.dot * F(2):
                    i -= 1
                del self.held[:i]
                return True
        return False

    def _fits(self, held):
        """Two lengths, about 3 to 1, and the short gaps a dot."""
        short, top = min(m for _, m in held), max(m for _, m in held)
        if top < 2 * short:
            return False
        cut = (short + top) // 2
        dots = sum(m for _, m in held if m < cut)
        dashes = sum(m for _, m in held if m >= cut)
        n = sum(3 if m >= cut else 1 for _, m in held)
        dot = F(dots + dashes) / F(n)
        if dot < self.dot_min or dot > self.dot_max:
            return False
        miss, k = F(0), 0
        for i, (g, m) in enumerate(held):
            est = F(m) / F(3) if m >= cut else F(m)
            miss += abs(est - dot)
            k += 1
            if i > 0 and F(g) < dot * F(2):
                miss += abs(F(g) - dot)
                k += 1
        miss = miss / (F(k) * dot)
        if miss > F(0.2):
            return False
        self.dot, self.miss, self.locked = dot, miss, True
        self.deb = max(int(dot / F(4)), 2)
        return True

    def _element(self, n):
        self.code = min(self.code * 2 + int(F(n) > self.dot * F(2)), 255)
        self.ended = self.spaced = self.lined = False

    def _space(self, n, out):
        """`n` samples since the key went up."""
        g = F(n)
        if not self.ended and g > self.dot * F(2):
            out.append(TABLE.get(self.code, "_"))
            self.code, self.ended = 1, True
        if not self.spaced and g > self.dot * F(5):
            out.append(" ")
            self.spaced = True
        if not self.lined and n > self.line:
            out.append("\n")
            self.lined = True
