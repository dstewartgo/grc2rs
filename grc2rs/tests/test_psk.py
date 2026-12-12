"""The PSK31 flowgraph as the radio runs it, as a plugin: weak signals, mistuning, neighbours, and noise alone."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

from grc2rs import codegen, graph, harness, plugin, pskgen  # noqa: E402
from grc2rs.grc import load  # noqa: E402
from test_rtty import errors  # noqa: E402

GRC = HERE.parents[1] / "examples" / "psk31_text.grc"
FS = 48000.0
TEXT = "CQ CQ de K7TEST K7TEST pse K. The quick brown fox jumps over the lazy dog 0123456789, name Sam."


class Psk31(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exe = harness.plugin_exe()
        cls.tmp = Path(tempfile.mkdtemp(prefix="grc2rs_psk_"))
        cls.plan = graph.plan(load(GRC))
        (cls.tmp / "p.fgp").write_bytes(plugin.build(cls.plan))

    def run_text(self, x: np.ndarray) -> str:
        x.astype(np.float32).tofile(self.tmp / "x.f32")
        r = harness.run_plugin(self.exe, self.tmp / "p.fgp", self.tmp / "x.f32", self.tmp / "out.txt")
        self.assertNotIn("error", r)
        return (self.tmp / "out.txt").read_bytes().decode("ascii")

    def check(self, most, **kw):
        with self.subTest(**kw):
            got = [self.run_text(pskgen.signal(TEXT, FS, seed=s, **kw)) for s in range(1, 9 if "snr_db" in kw else 2)]
            c = float(np.mean([errors(g.strip(), TEXT) for g in got]))
            print(f"  PSK31 {kw}: {100 * c:.1f}% of characters wrong")
            self.assertLessEqual(c, most)

    def test_levels(self):
        for amp in (0.9, 0.3, 0.001):
            self.check(0, amp=amp)

    def test_noise_levels(self):
        for snr, most in ((0, 0.015), (-5, 0.02), (-8, 0.05), (-10, 0.12)):
            self.check(most, snr_db=snr)

    def test_off_tune_drifting_and_off_speed(self):
        for tone in (962, 985, 1015.6, 1038):
            self.check(0.025, tone=tone, snr_db=0)
        self.check(0.02, drift=0.5, snr_db=0)
        for ppm in (-500, 500):
            self.check(0.02, clock=ppm, snr_db=0)

    def test_a_neighbour(self):
        for off, amp in ((100, 0.9), (150, 3.0)):
            x = pskgen.signal(TEXT, FS, snr_db=5)
            y = pskgen.signal("another station talking all the time " * 4, FS, tone=1000 + off, amp=amp, seed=4)[:len(x)]
            x[:len(y)] += y
            self.assertLessEqual(errors(self.run_text(x).strip(), TEXT), 0.03, (off, amp))

    def test_stations_in_turn(self):
        x = np.concatenate([pskgen.signal("cq de k7test pse k", FS, snr_db=10),
                            pskgen.signal("k7test de w1aw name Ann", FS, tone=1025, snr_db=10, seed=2),
                            pskgen.signal("w1aw de k7test tnx 73", FS, tone=985, amp=0.06, snr_db=10, seed=3)])
        got = [l.strip() for l in self.run_text(x).split("\n") if l.strip()]
        self.assertEqual(len(got), 3, got)
        for g, want in zip(got, ("cq de k7test pse k", "k7test de w1aw name Ann", "w1aw de k7test tnx 73")):
            self.assertLessEqual(errors(g, want), 0.1, got)

    def test_nothing_from_noise_a_tone_or_silence(self):
        t = self.run_text(np.random.default_rng(5).normal(0, 0.3, int(FS * 3600)))
        print(f"  PSK31, an hour of noise: {len(t)} characters")
        self.assertLess(len(t), 20)
        n = np.arange(int(FS * 20))
        self.assertEqual(self.run_text(0.3 * np.sin(2 * np.pi * 1003 / FS * n)), "")
        self.assertEqual(self.run_text(np.zeros(int(FS * 5))), "")

    def test_psk63_from_the_grc_alone(self):
        """Twice the speed: other numbers in the .grc, the same blocks."""
        sys.path.insert(0, str(HERE))
        from make_examples import Flow, psk31_text
        keep, Flow.write = Flow.write, lambda f, d=None: keep(f, self.tmp)
        try:
            grc = psk31_text("psk63_text", "PSK63 text", 62.5, 100)
        finally:
            Flow.write = keep
        (self.tmp / "q.fgp").write_bytes(plugin.build(graph.plan(load(grc))))
        pskgen.signal(TEXT, FS, baud=62.5, snr_db=3).tofile(self.tmp / "x.f32")
        r = harness.run_plugin(self.exe, self.tmp / "q.fgp", self.tmp / "x.f32", self.tmp / "out.txt")
        self.assertEqual(r.get("name"), "PSK63", r)
        self.assertLessEqual(errors((self.tmp / "out.txt").read_text().strip(), TEXT), 0.03)

    def test_both_receivers_agree(self):
        """The GNU Radio block's receiver and the radio's, from the same samples: clean, weak, off-tune and noise."""
        sys.path.insert(0, str(harness.REPO / "gr-grrt" / "python"))
        from grrt.psk import PskReceiver
        x = np.concatenate([pskgen.signal("CQ de W1AW K", FS, snr_db=s, tone=t, seed=k) for k, (s, t) in
                            enumerate(((None, 1000), (-8, 1020), (3, 970), (-12, 1000)))] + [np.zeros(48000, np.float32)])
        x = x[:len(x) // 384 * 384].astype(np.float32)
        text = self.run_text(x)
        iq = []
        for port in (0, 1):
            harness.build_and_run_pc(codegen.generate(self.plan, GRC, tap=True, port=port), self.tmp / "x.f32", self.tmp / "t.f32")
            iq.append(np.fromfile(self.tmp / "t.f32", np.float32))
        self.assertGreater(len(text), 20)
        self.assertEqual(text, PskReceiver(**{k: v for k, v in self.plan.sink.text.items() if k != "kind"}).feed(*iq))


if __name__ == "__main__":
    unittest.main()
