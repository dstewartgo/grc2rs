"""RTTY (ITA2) receiver for soft bits: the same steps as the radio's (runtime/src/text.rs, RttyTextSink).

Plain Python, no GNU Radio: the GNU Radio block and grc2rs's tests both use it.
"""

LTRS = b"\0E\nA SIU\0DRJNFCKTZLWHYPQOBG\0MXV\0"
FIGS = b"\x003\n- \x0087\0$4',!:(5\")2#6019?&\0./;\0"


class RttyReceiver:
    def __init__(self, samp_rate, baud=45.45, quality=0.75, usos=True):
        bit = samp_rate / baud
        self.at = [int((k + 0.5) * bit + 0.5) for k in range(7)]
        self.need, self.usos = 7 * quality, usos
        self.prev, self.t, self.k, self.code, self.sum = 0.0, 0, 7, 0, 0.0
        self.locked, self.held, self.figs = False, None, False

    def feed(self, soft):
        """Soft bits (+1 mark, -1 space) in, the characters they end as text."""
        out = []
        for x in soft:
            x = float(x)
            if self.k == 7:
                if self.prev > 0 and x <= 0:
                    self.t = self.k = self.code = 0
                    self.sum = 0.0
            else:
                self.t += 1
                if self.t == self.at[self.k]:
                    self._bit(x, out)
            self.prev = x
        return "".join(out)

    def _bit(self, x, out):
        mark, k = x > 0, self.k
        self.sum += abs(x)
        self.k += 1
        if k == 0:
            if mark:
                self.k = 7
        elif k < 6:
            self.code |= mark << (k - 1)
        elif not (mark and self.sum >= self.need):
            self.locked, self.held = False, None
        elif self.locked:
            self._print(self.code, out)
        elif self.held is None:
            self.held = self.code
        else:
            first, self.held, self.locked, self.figs = self.held, None, True, False
            self._print(first, out)
            self._print(self.code, out)

    def _print(self, c, out):
        if c in (27, 31):
            self.figs = c == 27
            return
        ch = (FIGS if self.figs else LTRS)[c]
        if ch == 32 and self.usos:
            self.figs = False
        if ch:
            out.append(chr(ch))
