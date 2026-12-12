"""Plugins: flowgraphs as data, all run by one program. The same bits as the compiled flowgraph, and bad files refused.

  python -m unittest tests.test_plugin      (from grc2rs/)
"""

from __future__ import annotations

import re
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from grc2rs import codegen, cwgen, graph, harness, plugin, pskgen, rttygen  # noqa: E402
from grc2rs.grc import GrcError, load  # noqa: E402

EX = HERE.parents[1] / "examples"
FS = 48000.0
TEXT = "CQ DE TEST 599 001 THE QUICK BROWN FOX"
ANY = 2**32 - 1  # cycles


class Plugins(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exe = harness.plugin_exe()
        cls.tmp = Path(tempfile.mkdtemp(prefix="grc2rs_plugin_"))

    def run_file(self, data: bytes, x: np.ndarray, *more) -> tuple[dict, bytes]:
        (self.tmp / "p.fgp").write_bytes(data)
        x.astype(np.float32).tofile(self.tmp / "x.f32")
        r = harness.run_plugin(self.exe, self.tmp / "p.fgp", self.tmp / "x.f32", self.tmp / "out", *more)
        return r, b"" if "error" in r else (self.tmp / "out").read_bytes()

    def test_the_same_bits_as_compiled(self):
        """Every example: each output sample identical to the generated Rust's."""
        seen = set()
        for grc in sorted(EX.glob("*.grc")):
            with self.subTest(grc=grc.name):
                p = graph.plan(load(grc))
                x = harness.test_signal(float(p.in_rate), 3.0)
                x.tofile(self.tmp / "in.f32")
                c = harness.build_and_run_pc(codegen.generate(p, grc, tap=True), self.tmp / "in.f32", self.tmp / "fw.f32")
                r, got = self.run_file(plugin.build(p, tap=True), x, ANY, "large")
                self.assertNotIn("error", r)
                want = (self.tmp / "fw.f32").read_bytes()
                self.assertGreater(len(want), 0)
                self.assertTrue(got == want, "not the same samples")
                seen |= {n.op[0] for n in p.order}
                print(f"  {grc.name}: identical ({len(want) // 4} samples); {r['ns_per_frame'] / 1000:.2f} us a frame "
                      f"on this PC, compiled {c['ns_per_frame'] / 1000:.2f}")
        print("  blocks no example has:", ", ".join(sorted(set(plugin.OPS) - seen - {"SAMPLES", "RTTY_TEXT", "CW_TEXT", "PSK_TEXT"})))

    def test_text_in_the_radios_room(self):
        for kind, x in (("cw", cwgen.signal(TEXT, FS, snr_db=6)), ("rtty", rttygen.signal(TEXT, FS, 45.45, snr_db=6)),
                        ("psk31", pskgen.signal(TEXT, FS, snr_db=6))):
            with self.subTest(kind):
                grc = EX / f"{kind}_text.grc"
                p = graph.plan(load(grc))
                data = plugin.build(p)
                r, got = self.run_file(data, x)
                self.assertNotIn("error", r)
                harness.build_and_run_text(codegen.generate(p, grc), self.tmp / "x.f32", self.tmp / "fw.txt")
                self.assertEqual(got, (self.tmp / "fw.txt").read_bytes())  # the compiled decoder's text
                self.assertIn(TEXT, got.decode())
                print(f"  {r['name']}: file {len(data)} bytes; {r['words']} of {r['room_words']} words, {r['floats']} of "
                      f"{r['room_floats']} floats; estimate {r['cycles']} cycles a frame ({r['cycles'] / 9600:.1f}%)")

    def test_a_new_mode_from_the_grc_alone(self):
        """RTTY at 75 baud, 850 Hz shift: other numbers in the .grc, the same program."""
        s = (EX / "rtty_text.grc").read_text(encoding="utf-8")
        for var, val in (("baud", "75"), ("mark", "1275"), ("space", "2125")):
            s, n = re.subn(rf"(- name: {var}\n  id: variable\n  parameters: {{value: )'[^']*'", rf"\g<1>'{val}'", s)
            self.assertEqual(n, 1, var)
        grc = self.tmp / "rtty75.grc"
        grc.write_text(s, encoding="utf-8")
        x = rttygen.signal(TEXT, FS, 75, mark=1275, space=2125, snr_db=10)
        r, got = self.run_file(plugin.build(graph.plan(load(grc)), name="RTTY75/850"), x)
        self.assertEqual(r.get("name"), "RTTY75/850", r)
        self.assertIn(TEXT, got.decode())

    def test_refused(self):
        p = graph.plan(load(EX / "rtty_text.grc"))
        good = plugin.build(p)
        x = np.zeros(384)

        def put(at: int, *b: int) -> bytes:  # with its CRC made good
            d = good[:at] + bytes(b) + good[at + len(b):]
            return d[:12] + struct.pack("<I", zlib.crc32(d[16:])) + d[16:]
        first = 44 + 4 * len(p.slots()[0])
        self.assertNotIn("error", self.run_file(put(0), x)[0])
        for why, data, want in (
                ("damaged", good[:100] + bytes([good[100] ^ 1]) + good[101:], "Crc"),
                ("not a plugin", b"NOPE" + good[4:], "File"),
                ("a later format", good[:4] + b"\x02" + good[5:], "Format"),
                ("a block the firmware lacks", put(first, 0x3F), "Unknown(0, 63)"),
                ("a buffer that isn't there", put(first + 2, 15), "Block(0)")):
            with self.subTest(why):
                self.assertEqual(self.run_file(data, x)[0].get("error"), want)
        self.assertRegex(self.run_file(good, x, 20_000)[0].get("error", ""), r"^Slow\(\d+\)$")
        with self.assertRaises(GrcError):  # ends in the speaker
            plugin.build(graph.plan(load(EX / "nbfm_audio.grc")))
        with self.assertRaises(GrcError):
            plugin.build(p, name="A name that is far too long")

    def test_damaged_files_never_crash_it(self):
        for grc in sorted(EX.glob("*.grc")):
            p = graph.plan(load(grc))
            for tap in ((False, True) if p.sink.text else (True,)):
                (self.tmp / "f.fgp").write_bytes(plugin.build(p, tap=tap))
                # what isn't for the radio: in a large room, or nothing would get past the loader
                more = [] if p.sink.text else ["large"]
                r = harness.run_plugin(self.exe, self.tmp / "f.fgp", "--fuzz", 20_000 if more else 100_000, *more)
                self.assertGreater(r["ran"], 0)
                self.assertGreater(r["refused"], 0)
                print(f"  {grc.name}{' (samples)' if tap else ''}: {r['refused']} refused, {r['ran']} ran")


if __name__ == "__main__":
    unittest.main()
