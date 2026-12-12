"""The RTTY flowgraph as the radio runs it: weak signals, mistuning, speed, and noise alone."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from grc2rs import codegen, cwgen, graph, harness, rttygen  # noqa: E402
from grc2rs.grc import load  # noqa: E402

GRC = HERE.parents[1] / "examples" / "rtty_text.grc"
FS = 48000.0
TEXT = "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG 0123456789 "


def errors(got: str, sent: str) -> float:
    """Character error rate (edit distance)."""
    prev = list(range(len(got) + 1))
    for i, a in enumerate(sent, 1):
        cur = [i]
        for j, b in enumerate(got, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (a != b)))
        prev = cur
    return prev[-1] / len(sent)


class Rtty(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = codegen.generate(graph.plan(load(GRC)), GRC)
        cls.tmp = Path(tempfile.mkdtemp(prefix="grc2rs_rtty_"))

    def run_text(self, x: np.ndarray) -> str:
        (x.astype(np.float32)).tofile(self.tmp / "in.f32")
        harness.build_and_run_text(self.src, self.tmp / "in.f32", self.tmp / "out.txt")
        return (self.tmp / "out.txt").read_bytes().decode("ascii")

    def cer(self, **kw) -> float:
        sent = TEXT * 4
        return errors(self.run_text(rttygen.signal(sent, FS, **kw)), sent)

    def test_clean_levels(self):
        for amp in (0.9, 0.1, 0.01):
            with self.subTest(amp=amp):
                self.assertEqual(self.cer(amp=amp), 0)

    def test_noise_levels(self):
        for snr, most in ((0, 0.0), (-3, 0.02), (-5, 0.15)):
            with self.subTest(snr=snr):
                c = self.cer(snr_db=snr)
                print(f"  {snr:+d} dB in 2.5 kHz: {100 * c:.1f}% of characters wrong")
                self.assertLessEqual(c, most)

    def test_mistuned(self):
        for off, most in ((-15, 0.02), (10, 0.02), (15, 0.02)):
            with self.subTest(off=off):
                c = self.cer(mark=2125.0 + off, space=2295.0 + off, snr_db=6)
                print(f"  {off:+d} Hz off: {100 * c:.1f}% wrong")
                self.assertLessEqual(c, most)

    def test_speed_and_stop(self):
        for baud, stop in ((45.0, 1.5), (46.0, 1.5), (45.45, 1.0), (45.45, 2.0)):
            with self.subTest(baud=baud, stop=stop):
                self.assertEqual(self.cer(baud=baud, stop=stop), 0)

    def test_noise_alone(self):
        x = np.random.default_rng(5).normal(0, 0.3, int(FS * 3600)).astype(np.float32)
        t = self.run_text(x)
        print(f"  an hour of noise: {len(t)} characters")
        self.assertLess(len(t), 60)

    def test_silence(self):
        self.assertEqual(self.run_text(np.zeros(int(FS * 5))), "")


class Cw(unittest.TestCase):
    """The Morse flowgraph the same way. One character of `TEXT` is allowed wrong where noise is."""

    @classmethod
    def setUpClass(cls):
        grc = GRC.with_name("cw_text.grc")
        cls.src = codegen.generate(graph.plan(load(grc)), grc)
        cls.tmp = Path(tempfile.mkdtemp(prefix="grc2rs_cw_"))

    run_text = Rtty.run_text

    def cer(self, **kw) -> float:
        sent = "CQ CQ DE W1AW W1AW K " + TEXT + "TU 73"
        got = [self.run_text(cwgen.signal(sent, FS, seed=s, **kw)) for s in range(1, 9 if "snr_db" in kw else 2)]
        return float(np.mean([errors(g.strip(), sent) for g in got]))

    def check(self, most, **kw):
        with self.subTest(**kw):
            c = self.cer(**kw)
            print(f"  CW {kw}: {100 * c:.1f}% of characters wrong")
            self.assertLessEqual(c, most)

    def test_speeds_and_levels(self):
        for wpm in (5, 8, 13, 20, 30, 45):
            self.check(0, wpm=wpm)
        for amp in (0.9, 0.01):
            self.check(0, amp=amp)

    def test_noise_levels(self):
        for snr, most in ((6, 0.005), (0, 0.01), (-3, 0.08)):
            self.check(most, snr_db=snr)

    def test_off_pitch(self):
        for tone in (600, 800):
            self.check(0.01, tone=tone, snr_db=6)

    def test_hand_sent(self):
        self.check(0, weight=2.5)
        self.check(0, weight=3.6)
        self.check(0.04, hand=0.1, snr_db=10)

    def test_noise_alone(self):
        t = self.run_text(np.random.default_rng(5).normal(0, 0.3, int(FS * 3600)).astype(np.float32))
        print(f"  CW, an hour of noise: {len(t)} characters")
        self.assertLess(len(t), 60)

    def test_senders_at_different_speeds(self):
        """After 3 s of silence the speed is found again, faster or slower; a short reply at the last one still prints."""
        for snr in (None, 6):
            x = [cwgen.signal(t, FS, wpm=w, lead_s=0.5, tail_s=3.5, snr_db=snr, seed=w) for t, w in
                 (("CQ DE TEST K", 15), ("THE QUICK BROWN FOX", 22), ("END OF TEST", 30), ("K", 30), ("THE LAZY DOG", 12))]
            got = self.run_text(np.concatenate(x))
            self.assertEqual([l.strip() for l in got.split("\n") if l.strip()],
                             ["CQ DE TEST K", "THE QUICK BROWN FOX", "END OF TEST", "K", "THE LAZY DOG"], snr)

    def test_noise_after_a_signal(self):
        s = cwgen.signal("CQ DE W1AW K", FS, snr_db=3)
        t = self.run_text(np.concatenate([s] + [np.random.default_rng(7).normal(0, 0.3, int(FS * 1800))]))
        print(f"  CW, half an hour of noise after a signal: {len(t) - 12} characters")
        self.assertLess(len(t), 50)

    def test_both_receivers_agree(self):
        """The GNU Radio block's receiver and the radio's, sample for sample: weak, noisy and clean signals in a row."""
        sys.path.insert(0, str(harness.REPO / "gr-grrt" / "python"))
        from grrt.cw import CwReceiver
        p = graph.plan(load(GRC.with_name("cw_text.grc")))
        x = np.concatenate([cwgen.signal("CQ DE W1AW K", FS, snr_db=s, wpm=w, seed=w) for s, w in
                            ((-5, 15), (None, 30), (-3, 12), (3, 40), (-7, 20), (None, 6))] + [np.zeros(48000, np.float32)])
        x = x[:len(x) // 384 * 384]
        text = self.run_text(x)
        harness.build_and_run_pc(codegen.generate(p, GRC.with_name("cw_text.grc"), tap=True), self.tmp / "in.f32", self.tmp / "tap.f32")
        want = CwReceiver(**{k: v for k, v in p.sink.text.items() if k != "kind"}).feed(np.fromfile(self.tmp / "tap.f32", np.float32))
        self.assertGreater(len(text), 30)
        self.assertEqual(text, want)

    def test_silence_and_a_steady_tone(self):
        self.assertEqual(self.run_text(np.zeros(int(FS * 5))), "")
        self.assertEqual(self.run_text(0.3 * np.sin(2 * np.pi * 700 / FS * np.arange(int(FS * 20)))), "")


if __name__ == "__main__":
    unittest.main()
