"""Registry of supported GRC blocks.

Each builder turns one GRC block (with evaluated parameters) into a `Node`
carrying three things:
  * how to instantiate it in the generated Rust (`rust_type`, `rust_new`, statics),
  * a numpy reference model (`ref`) used by the test harness as a second opinion
    next to real GNU Radio,
  * rate and cost facts the scheduler and budget report need.

v0 scope: real (float) streams only, vlen 1. That matches what the radio's
MCU actually sees: demodulated / discriminator audio from the BK4829.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable

import numpy as np
from scipy import signal as sps

from . import firdes as fd
from .grc import GrcError, RawBlock, RawGraph, to_float_list

# GRC blocks that only exist for the desktop (displays); dropped with a note.
IGNORED_PREFIXES = ("qtgui_",)
IGNORED_IDS = {"note", "virtual_sink", "virtual_source"}  # virtual_* handled in graph.py
# Rate-limiting blocks: meaningless on the radio (the ADC paces the graph).
PASSTHROUGH_IDS = {"blocks_throttle", "blocks_throttle2"}

RADIO_SOURCE_IDS = {"audio_source", "blocks_file_source"}
RADIO_SINK_IDS = {"audio_sink", "blocks_file_sink", "grrt_rtty_text_sink", "grrt_cw_text_sink", "grrt_psk_text_sink"}


# Settings of a block in a plugin (`Node.op`, written by plugin.py); a plain int is a word.
@dataclass(frozen=True)
class F32:
    v: float


@dataclass(frozen=True)
class F64:
    v: float


@dataclass(frozen=True)
class Taps:
    """Coefficients, f32, kept apart from the settings: where they start."""
    v: list[float]


@dataclass(frozen=True)
class Count:
    """The block's output samples a frame."""


@dataclass
class Node:
    name: str
    grc_id: str
    role: str  # source | sink | proc | gen | null
    n_in: int
    n_out: int
    ratio: Fraction = Fraction(1)  # output rate / input rate (proc)
    rate: Fraction | None = None  # fixed output rate (source, gen)
    rust_type: str = ""
    rust_new: str = ""
    statics: list[str] = field(default_factory=list)
    work_style: str = "unary"  # unary | nary | gen | none
    ref: Callable[..., np.ndarray] | None = None
    lead: int = 0  # output samples of delay this block adds versus GNU Radio
    ops_per_out: float = 1.0  # rough multiply-accumulates per output sample
    state_bytes: int = 0
    uses_f64: bool = False
    notes: list[str] = field(default_factory=list)
    declared_rate: float | None = None  # e.g. audio_sink samp_rate, checked by graph.py
    op: tuple | None = None  # in a plugin: the block's name in runtime/src/plugin.rs, its settings in order
    text: dict[str, Any] | None = None  # a text sink: its decoder's settings, for the tests' reference


class Ctx:
    def __init__(self, graph: RawGraph, block: RawBlock):
        self.g = graph
        self.b = block

    def raw(self, key: str, default: Any = None) -> Any:
        v = self.b.params.get(key, default)
        return default if v is None else v

    def ev(self, key: str, default: Any = None) -> Any:
        v = self.b.params.get(key)
        if v is None or (isinstance(v, str) and v.strip() == ""):
            if default is None:
                raise GrcError(f"{self.b.name}: parameter '{key}' is required")
            v = default
        return self.g.eval(v, f"{self.b.name}.{key}")

    def ev_int(self, key: str, default: Any = None) -> int:
        v = self.ev(key, default)
        if float(v) != int(v):
            raise GrcError(f"{self.b.name}: '{key}' must be an integer, got {v!r}")
        return int(v)

    def ev_float(self, key: str, default: Any = None) -> float:
        return float(self.ev(key, default))

    def ev_bool(self, key: str, default: Any = None) -> bool:
        v = self.ev(key, default)
        return bool(v)

    def require(self, key: str, allowed: set[str] | str, why: str = "") -> str:
        v = str(self.raw(key, "")).strip().strip("'\"")
        allowed = {allowed} if isinstance(allowed, str) else allowed
        if v not in allowed:
            extra = f" ({why})" if why else ""
            raise GrcError(f"{self.b.name}: {key}={v!r} is not supported yet; supported: "
                           f"{', '.join(sorted(allowed))}{extra}")
        return v

    def vlen1(self) -> None:
        if "vlen" in self.b.params and self.ev_int("vlen", "1") != 1:
            raise GrcError(f"{self.b.name}: vector streams (vlen > 1) are not supported yet")

    @property
    def ident(self) -> str:
        return rust_ident(self.b.name).upper()


def rust_ident(name: str) -> str:
    s = "".join(c if c.isalnum() else "_" for c in name)
    if not s or s[0].isdigit():
        s = "b_" + s
    return s


def f32_lit(x: float) -> str:
    x32 = np.float32(x)
    if not np.isfinite(x32):
        raise GrcError(f"constant {x} does not fit in f32")
    r = str(x32)  # shortest string that round-trips to the same f32
    if "e" not in r and "." not in r:
        r += ".0"
    return r


def f64_lit(x: float) -> str:
    r = repr(float(x))
    if "e" not in r and "." not in r and "inf" not in r and "nan" not in r:
        r += ".0"
    return r


def f32_array(name: str, vals: list[float]) -> str:
    body = ", ".join(f32_lit(v) for v in vals)
    return f"static {name}: [f32; {len(vals)}] = [{body}];"


def f64_array(name: str, vals: list[float]) -> str:
    body = ", ".join(f64_lit(v) for v in vals)
    return f"static {name}: [f64; {len(vals)}] = [{body}];"


def polyphase(taps: list[float], interp: int) -> tuple[int, list[list[float]]]:
    """Split taps into `interp` branches (branch j = taps[j::interp]), zero-padded,
    each reversed for the runtime's oldest-first dot product."""
    npb = -(-len(taps) // interp)
    padded = list(taps) + [0.0] * (npb * interp - len(taps))
    branches = [padded[j::interp][::-1] for j in range(interp)]
    return npb, branches


def branches_static(name: str, npb: int, branches: list[list[float]]) -> str:
    rows = ",\n    ".join("[" + ", ".join(f32_lit(v) for v in b) + "]" for b in branches)
    return f"static {name}: [[f32; {npb}]; {len(branches)}] = [\n    {rows}\n];"


# ---------------------------------------------------------------------------
# numpy reference models (whole-stream, GNU Radio semantics)
# ---------------------------------------------------------------------------

def _ref_fir(taps, dec):
    h = np.asarray(taps, dtype=np.float64)
    return lambda x: sps.lfilter(h, [1.0], x[0])[::dec]


def _ref_interp(taps, interp):
    h = np.asarray(taps, dtype=np.float64)

    def f(x):
        up = np.zeros(len(x[0]) * interp)
        up[::interp] = x[0]
        return sps.lfilter(h, [1.0], up)
    return f


def _ref_resampler(taps, interp, dec):
    h = np.asarray(taps, dtype=np.float64)
    npb = -(-len(taps) // interp)

    def f(x):
        up = np.zeros(len(x[0]) * interp)
        up[::interp] = x[0]
        full = np.convolve(up, h)[: len(up)]
        # GNU Radio's resampler starts once NPB inputs are present (no zero fill).
        return full[(npb - 1) * interp:][::dec]
    return f


def _ref_iir(ff, fb_signed):
    b = np.asarray(ff, dtype=np.float64)
    a = np.concatenate([[1.0], -np.asarray(fb_signed[1:], dtype=np.float64)]) if len(fb_signed) > 1 else np.array([1.0])
    return lambda x: sps.lfilter(b, a, x[0])


def _ma(x, d):
    return sps.lfilter(np.ones(d) / d, [1.0], x)


def _delay(x, n):
    return np.concatenate([np.zeros(n), x[: len(x) - n]]) if n else x


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def _source(c: Ctx) -> Node:
    if c.b.grc_id == "blocks_file_source":
        c.require("type", "float", "the radio delivers real audio samples")
        c.vlen1()
        rate = None
    else:
        if c.ev_int("num_outputs", "1") != 1:
            raise GrcError(f"{c.b.name}: only a single (mono) audio channel exists on the radio")
        rate = Fraction(c.ev("samp_rate", "samp_rate")).limit_denominator(1_000_000)
    return Node(c.b.name, c.b.grc_id, "source", 0, 1, rate=rate, work_style="none",
                notes=["radio receive audio (ADC) in"])


def _sink(c: Ctx) -> Node:
    declared = None
    if c.b.grc_id == "blocks_file_sink":
        c.require("type", "float", "the radio speaker takes real audio samples")
        c.vlen1()
    else:
        if c.ev_int("num_inputs", "1") != 1:
            raise GrcError(f"{c.b.name}: only a single (mono) speaker exists on the radio")
        declared = float(c.ev("samp_rate", "samp_rate"))
    return Node(c.b.name, c.b.grc_id, "sink", 1, 0, work_style="none", declared_rate=declared,
                notes=["radio speaker (DAC) out"])


def _rtty_text_sink(c: Ctx) -> Node:
    """The flowgraph ends in text on the radio's screen (gr-grrt's RTTY Text Display)."""
    fs, baud, q = c.ev_float("samp_rate", "6000"), c.ev_float("baud", "45.45"), c.ev_float("quality", "0.75")
    usos = c.ev_bool("usos", "True")
    if not 0 < q < 1:
        raise GrcError(f"{c.b.name}: quality must be between 0 and 1")
    if fs / baud < 8:
        raise GrcError(f"{c.b.name}: needs at least 8 samples a bit, has {fs / baud:.3g}")
    at = rtty_at(fs / baud)
    if at[-1] > 65535:
        raise GrcError(f"{c.b.name}: {fs / baud:.0f} samples a bit is too many")
    return Node(c.b.name, c.b.grc_id, "sink", 1, 0, work_style="text", declared_rate=fs,
                op=("RTTY_TEXT", *at, F32(q), int(usos)),
                rust_type="RttyTextSink", rust_new=f"RttyTextSink::new({at}, {f32_lit(q)}, {str(usos).lower()})",
                text={"kind": "rtty", "samp_rate": fs, "baud": baud, "quality": q, "usos": usos}, ops_per_out=2, state_bytes=40,
                notes=[f"RTTY {baud:g} baud, text to the display"])


def _cw_text_sink(c: Ctx) -> Node:
    """Morse text on the radio's screen (gr-grrt's CW Text Display)."""
    fs, q = c.ev_float("samp_rate", "500"), c.ev_float("quality", "0.75")
    lo, hi = c.ev_float("min_wpm", "5"), c.ev_float("max_wpm", "45")
    if not 0 < q < 1:
        raise GrcError(f"{c.b.name}: quality must be between 0 and 1")
    if not 0 < lo < hi:
        raise GrcError(f"{c.b.name}: the slowest speed must be above 0 and below the fastest")
    if 1.2 / hi * fs < 6:
        raise GrcError(f"{c.b.name}: needs at least 6 samples a dot at {hi:g} wpm, has {1.2 / hi * fs:.3g}")
    if 3 * fs > 60000:
        raise GrcError(f"{c.b.name}: the sample rate must be 20 kHz or less (500 Hz is plenty)")
    return Node(c.b.name, c.b.grc_id, "sink", 1, 0, work_style="text", declared_rate=fs, rust_type="CwTextSink",
                op=("CW_TEXT", F32(fs), F32(q), F32(lo), F32(hi)),
                rust_new=f"CwTextSink::new({fs!r}, {f32_lit(q)}, {lo!r}, {hi!r})",
                text={"kind": "cw", "samp_rate": fs, "quality": q, "min_wpm": lo, "max_wpm": hi}, ops_per_out=40,
                state_bytes=136, notes=[f"Morse {lo:g}-{hi:g} wpm, text to the display"])


def _psk_text_sink(c: Ctx) -> Node:
    """PSK31 text on the radio's screen (gr-grrt's PSK Text Display), from the signal's I and Q."""
    fs, baud, q = c.ev_float("samp_rate", "500"), c.ev_float("baud", "31.25"), c.ev_float("quality", "0.5")
    if not 0 < q < 1:
        raise GrcError(f"{c.b.name}: quality must be between 0 and 1")
    sps = fs / baud
    if sps != int(sps) or not 8 <= sps <= 16:
        raise GrcError(f"{c.b.name}: needs a whole number of samples a bit, 8 to 16, has {sps:g}")
    return Node(c.b.name, c.b.grc_id, "sink", 2, 0, work_style="text", declared_rate=fs, rust_type="PskTextSink",
                op=("PSK_TEXT", int(sps), F32(q)), rust_new=f"PskTextSink::new({int(sps)}, {f32_lit(q)})",
                text={"kind": "psk", "samp_rate": fs, "baud": baud, "quality": q}, ops_per_out=1200,
                state_bytes=1240, notes=[f"BPSK {baud:g} baud, text to the display"])


def rtty_at(bit: float) -> list[int]:
    """Where the seven bits are read, in samples after the fall (the same in gr-grrt's rtty.py)."""
    return [int((k + 0.5) * bit + 0.5) for k in range(7)]


def _null_sink(c: Ctx) -> Node:
    c.require("type", "float")
    c.vlen1()
    n = c.ev_int("num_inputs", "1")
    return Node(c.b.name, c.b.grc_id, "null", n, 0, work_style="none")


def _mult_const(c: Ctx) -> Node:
    c.require("type", "float")
    c.vlen1()
    k = float(c.ev("const", "1"))
    return Node(c.b.name, c.b.grc_id, "proc", 1, 1, op=("MULTIPLY_CONST", F32(k)), rust_type="MultiplyConst",
                rust_new=f"MultiplyConst::new({f32_lit(k)})", ref=lambda x: x[0] * np.float32(k))


def _add_const(c: Ctx) -> Node:
    c.require("type", "float")
    c.vlen1()
    k = float(c.ev("const", "0"))
    return Node(c.b.name, c.b.grc_id, "proc", 1, 1, op=("ADD_CONST", F32(k)), rust_type="AddConst",
                rust_new=f"AddConst::new({f32_lit(k)})", ref=lambda x: x[0] + np.float32(k))


def _nary(kind: str, op: Callable[[np.ndarray, np.ndarray], np.ndarray]):
    def build(c: Ctx) -> Node:
        c.require("type", "float")
        c.vlen1()
        n = c.ev_int("num_inputs", "2")
        if n < 1:
            raise GrcError(f"{c.b.name}: num_inputs must be >= 1")

        def ref(xs):
            m = min(len(v) for v in xs)
            acc = xs[0][:m].copy()
            for v in xs[1:]:
                acc = op(acc, v[:m])
            return acc
        return Node(c.b.name, c.b.grc_id, "proc", n, 1, op=(kind.upper(),), rust_type=kind, rust_new=f"{kind}::new()",
                    work_style="nary", ref=ref, ops_per_out=max(1, n - 1))
    return build


def _abs(c: Ctx) -> Node:
    c.require("type", "float")
    c.vlen1()
    return Node(c.b.name, c.b.grc_id, "proc", 1, 1, op=("ABS",), rust_type="Abs", rust_new="Abs::new()",
                ref=lambda x: np.abs(x[0]))


def _threshold(c: Ctx) -> Node:
    lo, hi, init = c.ev_float("low", "-100"), c.ev_float("high", "100"), c.ev_float("init", "0")

    def ref(x):
        out = np.empty(len(x[0]))
        s = init
        for i, v in enumerate(x[0]):
            if v > hi:
                s = 1.0
            elif v < lo:
                s = 0.0
            out[i] = s
        return out
    return Node(c.b.name, c.b.grc_id, "proc", 1, 1, op=("THRESHOLD", F32(lo), F32(hi), F32(init)), rust_type="Threshold",
                rust_new=f"Threshold::new({f32_lit(lo)}, {f32_lit(hi)}, {f32_lit(init)})", ref=ref)


def _delay_blk(c: Ctx) -> Node:
    c.require("type", "float")
    c.vlen1()
    if c.ev_int("num_ports", "1") != 1:
        raise GrcError(f"{c.b.name}: multi-port delay is not supported yet")
    n = c.ev_int("delay", "0")
    if n < 0:
        raise GrcError(f"{c.b.name}: negative delay is not supported")
    if n == 0:
        return Node(c.b.name, c.b.grc_id, "proc", 1, 1, op=("MULTIPLY_CONST", F32(1.0)), rust_type="MultiplyConst",
                    rust_new="MultiplyConst::new(1.0)", ref=lambda x: x[0], ops_per_out=0)
    return Node(c.b.name, c.b.grc_id, "proc", 1, 1, op=("DELAY", n), rust_type=f"Delay<{n}>", rust_new=f"Delay::<{n}>::new()",
                ref=lambda x: _delay(x[0], n), state_bytes=4 * n, ops_per_out=0)


def align_delay(name: str, n: int) -> Node:
    """Compiler-inserted delay that lines up branches with different resampler
    start-up delays, so a merge sees the same alignment GNU Radio does."""
    return Node(name, "(alignment)", "proc", 1, 1, op=("DELAY", n), rust_type=f"Delay<{n}>", rust_new=f"Delay::<{n}>::new()",
                ref=lambda x: x[0], state_bytes=4 * n, ops_per_out=0,
                notes=[f"inserted: {n}-sample alignment delay"])


def _fir_common(c: Ctx, taps: list[float], decim: int, interp: int) -> Node:
    if not taps:
        raise GrcError(f"{c.b.name}: filter has no taps")
    if decim < 1 or interp < 1:
        raise GrcError(f"{c.b.name}: decimation/interpolation must be >= 1")
    if interp == 1:
        nt = len(taps)
        name = f"RTAPS_{c.ident}"
        return Node(c.b.name, c.b.grc_id, "proc", 1, 1, ratio=Fraction(1, decim),
                    op=("FIR", nt, decim, Taps(taps[::-1])),
                    rust_type=f"FirFilter<{nt}, {decim}>", rust_new=f"FirFilter::<{nt}, {decim}>::new(&{name})",
                    statics=[f32_array(name, taps[::-1])], ref=_ref_fir(taps, decim),
                    ops_per_out=nt, state_bytes=4 * nt,
                    notes=[f"{nt} taps" + (f", decimate by {decim}" if decim > 1 else "")])
    npb, br = polyphase(taps, interp)
    name = f"BRANCHES_{c.ident}"
    return Node(c.b.name, c.b.grc_id, "proc", 1, 1, ratio=Fraction(interp),
                op=("INTERP_FIR", npb, interp, Taps(sum(br, []))),
                rust_type=f"InterpFir<{npb}, {interp}>", rust_new=f"InterpFir::<{npb}, {interp}>::new(&{name})",
                statics=[branches_static(name, npb, br)], ref=_ref_interp(taps, interp),
                ops_per_out=npb, state_bytes=4 * npb, notes=[f"{len(taps)} taps, interpolate by {interp}"])


def _fir_filter(c: Ctx) -> Node:
    c.require("type", "fff", "only real taps on real samples for now")
    taps = to_float_list(c.ev("taps"), f"{c.b.name}.taps")
    return _fir_common(c, taps, c.ev_int("decim", "1"), 1)


def _interp_fir(c: Ctx) -> Node:
    c.require("type", "fff", "only real taps on real samples for now")
    taps = to_float_list(c.ev("taps"), f"{c.b.name}.taps")
    return _fir_common(c, taps, 1, c.ev_int("interp", "1"))


def _windowed(kind: str):
    def build(c: Ctx) -> Node:
        t = c.require("type", {"fir_filter_fff", "interp_fir_filter_fff"}, "only real filters for now")
        args = [c.ev_float("gain", "1"), c.ev_float("samp_rate", "samp_rate")]
        if kind in ("low_pass", "high_pass"):
            args += [c.ev_float("cutoff_freq"), c.ev_float("width")]
        else:
            args += [c.ev_float("low_cutoff_freq"), c.ev_float("high_cutoff_freq"), c.ev_float("width")]
        args += [int(c.ev("win", "window.WIN_HAMMING")), c.ev_float("beta", "6.76")]
        try:
            taps = getattr(fd.firdes, kind)(*args)
        except (ValueError, NotImplementedError) as e:
            raise GrcError(f"{c.b.name}: {e}") from e
        if t.startswith("interp"):
            return _fir_common(c, taps, 1, c.ev_int("interp", "1"))
        return _fir_common(c, taps, c.ev_int("decim", "1"), 1)
    return build


def _resampler(c: Ctx) -> Node:
    c.require("type", "fff", "only real taps on real samples for now")
    interp, decim = c.ev_int("interp", "1"), c.ev_int("decim", "1")
    if interp < 1 or decim < 1:
        raise GrcError(f"{c.b.name}: interp/decim must be >= 1")
    taps_v = c.ev("taps", "[]")
    taps = to_float_list(taps_v, f"{c.b.name}.taps") if taps_v not in (None, "", []) else []
    if not taps:
        # GNU Radio reduces the ratio before designing default taps.
        g = math.gcd(interp, decim)
        interp, decim = interp // g, decim // g
        fbw = c.ev_float("fbw", "0")
        if fbw <= 0:
            fbw = 0.4
        taps = fd.design_resampler_filter(interp, decim, fbw)
    npb, br = polyphase(taps, interp)
    lead = (npb - 1) * interp // decim
    name = f"BRANCHES_{c.ident}"
    # Queue capacity: lead + one frame of output + slack; finalised by graph.py
    # once the frame size is known (placeholder {CAP}).
    return Node(c.b.name, c.b.grc_id, "proc", 1, 1, ratio=Fraction(interp, decim),
                op=("RESAMPLER", npb, interp, decim, Taps(sum(br, []))),
                rust_type=f"RationalResampler<{npb}, {interp}, {decim}, {{CAP}}>",
                rust_new=f"RationalResampler::<{npb}, {interp}, {decim}, {{CAP}}>::new(&{name})",
                statics=[branches_static(name, npb, br)], ref=_ref_resampler(taps, interp, decim),
                lead=lead, ops_per_out=npb, state_bytes=4 * npb,
                notes=[f"{len(taps)} taps, {interp}/{decim}, output delayed {lead} samples vs GNU Radio"])


def _iir(c: Ctx) -> Node:
    c.require("type", "ffd", "only real IIR filters for now")
    ff = to_float_list(c.ev("fftaps"), f"{c.b.name}.fftaps")
    fb = to_float_list(c.ev("fbtaps"), f"{c.b.name}.fbtaps")
    oldstyle = c.ev_bool("oldstyle", "True")
    return _iir_node(c, ff, fb, oldstyle)


def _iir_node(c: Ctx, ff: list[float], fb: list[float], oldstyle: bool) -> Node:
    if not ff:
        raise GrcError(f"{c.b.name}: IIR needs at least one feed-forward tap")
    fb = fb or [1.0]
    signed = list(fb) if oldstyle else [-v for v in fb]
    a, b = f"IIR_FF_{c.ident}", f"IIR_FB_{c.ident}"
    return Node(c.b.name, c.b.grc_id, "proc", 1, 1,
                op=("IIR", len(ff), len(fb), *map(F64, ff), *map(F64, signed)),
                rust_type=f"Iir<{len(ff)}, {len(fb)}>", rust_new=f"Iir::<{len(ff)}, {len(fb)}>::new(&{a}, &{b})",
                statics=[f64_array(a, ff), f64_array(b, signed)], ref=_ref_iir(ff, signed),
                ops_per_out=len(ff) + len(fb) - 1, state_bytes=4 * len(ff) + 8 * len(fb), uses_f64=True,
                notes=[f"order {max(len(ff), len(fb)) - 1}, double precision"])


def _fm_deemph(c: Ctx) -> Node:
    fs, tau = c.ev_float("samp_rate"), c.ev_float("tau", "75e-6")
    # Mirrors gnuradio/analog/fm_emph.py (3.10)
    w_c = 1.0 / tau
    w_ca = 2.0 * fs * math.tan(w_c / (2.0 * fs))
    k = -w_ca / (2.0 * fs)
    z1 = -1.0
    p1 = (1.0 + k) / (1.0 - k)
    b0 = -k / (1.0 - k)
    return _iir_node(c, [b0 * 1.0, b0 * -z1], [1.0, -p1], False)


def _single_pole(c: Ctx) -> Node:
    c.require("type", "float")
    c.vlen1()
    alpha = c.ev_float("alpha", "1.0")
    return Node(c.b.name, c.b.grc_id, "proc", 1, 1, op=("SINGLE_POLE", F64(alpha)), rust_type="SinglePoleIir",
                rust_new=f"SinglePoleIir::new({f64_lit(alpha)})",
                ref=lambda x: sps.lfilter([alpha], [1.0, -(1.0 - alpha)], x[0]), ops_per_out=2, uses_f64=True)


def _moving_avg(c: Ctx) -> Node:
    c.require("type", "float")
    c.vlen1()
    n, scale = c.ev_int("length", "1000"), c.ev_float("scale", "1")
    if n < 1:
        raise GrcError(f"{c.b.name}: length must be >= 1")
    return Node(c.b.name, c.b.grc_id, "proc", 1, 1, op=("MOVING_AVERAGE", n, F32(scale)), rust_type=f"MovingAverage<{n}>",
                rust_new=f"MovingAverage::<{n}>::new({f32_lit(scale)})",
                ref=lambda x: sps.lfilter(np.ones(n), [1.0], x[0]) * scale, ops_per_out=2, state_bytes=4 * n)


def _dc_blocker(c: Ctx) -> Node:
    c.require("type", "ff", "only real DC blockers for now")
    d = c.ev_int("length", "32")
    long_form = c.ev_bool("long_form", "True")
    if d < 1:
        raise GrcError(f"{c.b.name}: length must be >= 1")
    dl = (2 if long_form else 1) * (d - 1)
    stages = 4 if long_form else 2

    def ref(x):
        y = x[0]
        for _ in range(stages):
            y = _ma(y, d)
        return _delay(x[0], dl) - y
    return Node(c.b.name, c.b.grc_id, "proc", 1, 1, op=("DC_BLOCKER", d, int(long_form)), rust_type=f"DcBlocker<{d}, {dl}>",
                rust_new=f"DcBlocker::<{d}, {dl}>::new({'true' if long_form else 'false'})", ref=ref,
                ops_per_out=3 * stages, state_bytes=4 * (4 * d + dl))


def _agc(c: Ctx) -> Node:
    c.require("type", "float")
    rate, ref_, gain, maxg = (c.ev_float("rate", "1e-4"), c.ev_float("reference", "1.0"),
                              c.ev_float("gain", "1.0"), c.ev_float("max_gain", "65536"))

    def ref(x):
        out = np.empty(len(x[0]), dtype=np.float32)
        g = np.float32(gain)
        r, rf, mg = np.float32(rate), np.float32(ref_), np.float32(maxg)
        for i, v in enumerate(x[0].astype(np.float32)):
            y = v * g
            g = g + r * (rf - abs(y))
            if mg > 0 and g > mg:
                g = mg
            out[i] = y
        return out
    return Node(c.b.name, c.b.grc_id, "proc", 1, 1, op=("AGC", F32(rate), F32(ref_), F32(gain), F32(maxg)), rust_type="Agc",
                rust_new=f"Agc::new({f32_lit(rate)}, {f32_lit(ref_)}, {f32_lit(gain)}, {f32_lit(maxg)})",
                ref=ref, ops_per_out=4)


_WAVES = {100: "Const", 101: "Sin", 102: "Cos", 103: "Square", 104: "Triangle", 105: "Saw"}


def _float_to_fixed(x: float) -> int:
    """gr::fxpt::float_to_fixed, in float32 like the C++."""
    x32 = np.float32(x)
    pi32 = np.float32(math.pi)
    d = int(math.floor(float(x32 / np.float32(2) / pi32 + np.float32(0.5))))
    x32 = np.float32(x32 - np.float32(d) * np.float32(2) * pi32)
    v = int(np.float32(x32) * np.float32(2147483648.0) / pi32)
    return max(-2147483648, min(2147483647, v))


def _sig_source(c: Ctx) -> Node:
    c.require("type", "float")
    fs = c.ev_float("samp_rate", "samp_rate")
    wave = int(c.ev("waveform", "analog.GR_COS_WAVE"))
    if wave not in _WAVES:
        raise GrcError(f"{c.b.name}: unknown waveform {wave}")
    freq, amp = c.ev_float("freq", "1000"), c.ev_float("amp", "1")
    off, ph = c.ev_float("offset", "0"), c.ev_float("phase", "0")
    inc = _float_to_fixed(2 * math.pi * freq / fs)
    p0 = _float_to_fixed(ph)
    w = _WAVES[wave]

    def ref(n):
        ph_i = (p0 + inc * np.arange(n, dtype=np.int64)) & 0xFFFFFFFF
        ph_i = np.where(ph_i >= 2**31, ph_i - 2**32, ph_i)
        p = ph_i * (math.pi / 2**31)
        v = {"Const": np.full(n, amp), "Sin": amp * np.sin(p), "Cos": amp * np.cos(p),
             "Square": np.where(ph_i < 0, amp, 0.0), "Triangle": amp * (1 - np.abs(p) / math.pi),
             "Saw": amp * (p / (2 * math.pi) + 0.5)}[w]
        return v + off
    return Node(c.b.name, c.b.grc_id, "gen", 0, 1, rate=Fraction(fs).limit_denominator(1_000_000),
                op=("SIG_SOURCE", wave - 100, p0, inc, F32(amp), F32(off), Count()),
                rust_type="SigSource",
                rust_new=f"SigSource::new(Waveform::{w}, {p0}, {inc}, {f32_lit(amp)}, {f32_lit(off)})",
                work_style="gen", ref=ref, ops_per_out=10 if w in ("Sin", "Cos") else 2,
                notes=[f"{w.lower()} {freq:g} Hz"])


BUILDERS: dict[str, Callable[[Ctx], Node]] = {
    "audio_source": _source,
    "blocks_file_source": _source,
    "audio_sink": _sink,
    "blocks_file_sink": _sink,
    "grrt_rtty_text_sink": _rtty_text_sink,
    "grrt_cw_text_sink": _cw_text_sink,
    "grrt_psk_text_sink": _psk_text_sink,
    "blocks_null_sink": _null_sink,
    "blocks_multiply_const_vxx": _mult_const,
    "blocks_multiply_const_ff": _mult_const,
    "blocks_add_const_vxx": _add_const,
    "blocks_add_const_ff": _add_const,
    "blocks_add_xx": _nary("Add", np.add),
    "blocks_sub_xx": _nary("Sub", np.subtract),
    "blocks_multiply_xx": _nary("Multiply", np.multiply),
    "blocks_divide_xx": _nary("Divide", np.divide),
    "blocks_abs_xx": _abs,
    "blocks_threshold_ff": _threshold,
    "blocks_delay": _delay_blk,
    "blocks_moving_average_xx": _moving_avg,
    "fir_filter_xxx": _fir_filter,
    "interp_fir_filter_xxx": _interp_fir,
    "low_pass_filter": _windowed("low_pass"),
    "high_pass_filter": _windowed("high_pass"),
    "band_pass_filter": _windowed("band_pass"),
    "band_reject_filter": _windowed("band_reject"),
    "rational_resampler_xxx": _resampler,
    "iir_filter_xxx": _iir,
    "single_pole_iir_filter_xx": _single_pole,
    "analog_fm_deemph": _fm_deemph,
    "dc_blocker_xx": _dc_blocker,
    "analog_agc_xx": _agc,
    "analog_sig_source_x": _sig_source,
}


def build_node(graph: RawGraph, block: RawBlock) -> Node:
    fn = BUILDERS.get(block.grc_id)
    if fn is None:
        raise GrcError(f"{block.name}: block '{block.grc_id}' is not supported yet")
    return fn(Ctx(graph, block))
