"""End-to-end tests: each case is compiled, run as Rust on the PC, and compared
against numpy models and (when installed) real GNU Radio.

    cd grc2rs && python -m unittest discover -s tests -v

Set GRC2RS_SKIP_TARGET=1 to skip the Cortex-M4F builds, GRC2RS_NO_GR=1 to
skip GNU Radio.
"""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import make_examples as mx  # noqa: E402

from grc2rs.__main__ import main  # noqa: E402

EXAMPLES = HERE.parents[1] / "examples"


def run_cli(*args: str) -> tuple[int, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(list(args))
    return code, out.getvalue() + err.getvalue()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="grc2rs_test_"))

    def e2e(self, grc: Path, *extra: str) -> str:
        args = ["test", str(grc), "--seconds", "1", "--keep", str(self.tmp / "run")]
        if os.environ.get("GRC2RS_SKIP_TARGET"):
            args.append("--no-target")
        if os.environ.get("GRC2RS_NO_GR"):
            args.append("--no-gnuradio")
        code, text = run_cli(*args, *extra)
        self.assertEqual(code, 0, text)
        self.assertIn("PASS  vs numpy", text)
        if not os.environ.get("GRC2RS_NO_GR") and "GNU Radio not found" not in text:
            self.assertIn("PASS  vs GNU Radio", text)
        return text


class Examples(Base):
    def test_examples(self):
        for grc in sorted(EXAMPLES.glob("*.grc")):
            with self.subTest(grc.name):
                self.e2e(grc)


class Cases(Base):
    def flow(self, ident: str) -> mx.Flow:
        f = mx.Flow(ident, ident)
        f.var("samp_rate", 48000)
        return f

    def test_resampler_reducible_ratio_default_taps(self):
        f = self.flow("rs_4_2")
        f.connect(mx.src(f), f.add("rs", "rational_resampler_xxx", type="fff", interp="4", decim="2",
                                   taps="[]", fbw="0.3"),
                  f.add("back", "rational_resampler_xxx", type="fff", interp="1", decim="2", taps="[]", fbw="0"),
                  mx.snk(f))
        self.e2e(f.write(self.tmp))

    def test_resampler_explicit_taps(self):
        f = self.flow("rs_taps")
        f.var("taps", "firdes.low_pass(3, 3*samp_rate, 7000, 4000)")
        f.connect(mx.src(f), f.add("rs", "rational_resampler_xxx", type="fff", interp="3", decim="4",
                                   taps="taps", fbw="0"),
                  f.add("up", "rational_resampler_xxx", type="fff", interp="4", decim="3", taps="[]", fbw="0"),
                  mx.snk(f))
        self.e2e(f.write(self.tmp))

    def test_all_waveforms(self):
        f = self.flow("waves")
        acc = mx.src(f)
        waves = ["CONST", "SIN", "COS", "SQR", "TRI", "SAW"]
        for i, w in enumerate(waves):
            g = f.add(f"g_{w.lower()}", "analog_sig_source_x", type="float", samp_rate="samp_rate",
                      waveform=f"analog.GR_{w}_WAVE", freq=str(317.0 * (i + 1)), amp=str(0.1 + 0.05 * i),
                      offset=str(0.01 * i), phase=str(0.4 * i), showports="False")
            a = f.add(f"add_{i}", "blocks_add_xx", type="float", num_inputs="2", vlen="1")
            f.connect(acc, (a, 0))
            f.connect(g, (a, 1))
            acc = a
        f.connect(acc, mx.snk(f))
        self.e2e(f.write(self.tmp))

    def test_interp_windowed_and_audio_source(self):
        f = self.flow("interp_audio")
        f.var("in_rate", 16000)
        a = f.add("mic", "audio_source", samp_rate="in_rate", device_name="", ok_to_block="True", num_outputs="1")
        lp = f.add("lp_up", "low_pass_filter", type="interp_fir_filter_fff", decim="1", interp="3", gain="3",
                   samp_rate="3*in_rate", cutoff_freq="5000", width="2000", win="window.WIN_KAISER", beta="8")
        f.connect(a, lp, mx.snk(f))
        self.e2e(f.write(self.tmp))

    def test_virtual_connections(self):
        f = self.flow("virtual")
        r = mx.src(f)
        vs = f.add("vsink", "virtual_sink", stream_id="rx")
        vo = f.add("vsrc", "virtual_source", stream_id="rx")
        f.connect(r, vs)
        f.connect(vo, f.add("half", "blocks_multiply_const_vxx", type="float", const="0.5", vlen="1"), mx.snk(f))
        self.e2e(f.write(self.tmp))


class Errors(Base):
    def flow_with(self, ident: str, *blocks) -> Path:
        f = mx.Flow(ident, ident)
        f.var("samp_rate", 48000)
        chain = [mx.src(f)]
        for name, bid, params in blocks:
            chain.append(f.add(name, bid, **params))
        chain.append(mx.snk(f))
        f.connect(*chain)
        return f.write(self.tmp)

    def test_unsupported_block(self):
        grc = self.flow_with("bad", ("q", "analog_quadrature_demod_cf", {"gain": "1"}))
        code, text = run_cli("check", str(grc))
        self.assertEqual(code, 2)
        self.assertIn("analog_quadrature_demod_cf", text)

    def test_complex_type_rejected(self):
        grc = self.flow_with("cplx", ("m", "blocks_multiply_const_vxx", {"type": "complex", "const": "1", "vlen": "1"}))
        code, text = run_cli("check", str(grc))
        self.assertEqual(code, 2)
        self.assertIn("type='complex'", text)

    def test_bad_frame_size(self):
        grc = self.flow_with("frame", ("rs", "rational_resampler_xxx",
                                       {"type": "fff", "interp": "2", "decim": "3", "taps": "[]", "fbw": "0"}),
                             ("up", "rational_resampler_xxx",
                              {"type": "fff", "interp": "3", "decim": "2", "taps": "[]", "fbw": "0"}))
        code, text = run_cli("check", str(grc), "--frame", "100")
        self.assertEqual(code, 2)
        self.assertIn("multiple of 3", text)

    def test_sink_rate_mismatch(self):
        grc = self.flow_with("rate", ("dec", "fir_filter_xxx", {"type": "fff", "decim": "2", "taps": "[1]",
                                                                "samp_delay": "0"}))
        code, text = run_cli("check", str(grc))
        self.assertEqual(code, 2)
        self.assertIn("24000", text)


if __name__ == "__main__":
    unittest.main()
