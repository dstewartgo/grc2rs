"""Generate the example .grc flowgraphs in ../../examples (GNU Radio 3.10 file format).

They open in GNU Radio Companion like any hand-drawn flowgraph; they are
generated only so the set stays consistent. Run: python tests/make_examples.py
"""

from __future__ import annotations

from pathlib import Path

import yaml

EX = Path(__file__).resolve().parents[2] / "examples"


class Flow:
    def __init__(self, ident: str, title: str, gui: bool = False):
        self.ident, self.title, self.gui = ident, title, gui
        self.blocks: list[dict] = []
        self.conns: list[list[str]] = []
        self._x = 8

    def add(self, name: str, bid: str, /, state: str = "enabled", **params) -> str:
        p = {k: (v if isinstance(v, str) else repr(v)) for k, v in params.items()}
        p.setdefault("comment", "")
        if not bid.startswith(("variable", "import", "qtgui_range", "parameter")):
            p.setdefault("affinity", "")
            p.setdefault("alias", "")
            p.setdefault("maxoutbuf", "0")
            p.setdefault("minoutbuf", "0")
        self.blocks.append({
            "name": name, "id": bid, "parameters": p,
            "states": {"bus_sink": False, "bus_source": False, "bus_structure": None,
                       "coordinate": [self._x, 200 + 60 * (len(self.blocks) % 4)], "rotation": 0, "state": state},
        })
        self._x += 180
        return name

    def var(self, name: str, value) -> str:
        return self.add(name, "variable", value=value if isinstance(value, str) else repr(value))

    def connect(self, *chain: str | tuple[str, int]) -> None:
        def ep(x):
            return (x, 0) if isinstance(x, str) else x
        for a, b in zip(chain, chain[1:]):
            (s, sp), (d, dp) = ep(a), ep(b)
            self.conns.append([s, str(sp), d, str(dp)])

    def write(self, directory: Path | None = None) -> Path:
        doc = {
            "options": {
                "parameters": {
                    "author": "grc2rs examples", "catch_exceptions": "True", "category": "[GRC Hier Blocks]",
                    "cmake_opt": "", "comment": "", "copyright": "", "description": "", "gen_cmake": "On",
                    "gen_linking": "dynamic", "generate_options": "qt_gui" if self.gui else "no_gui",
                    "hier_block_src_path": ".:", "id": self.ident, "max_nouts": "0", "output_language": "python",
                    "placement": "(0,0)", "qt_qss_theme": "", "realtime_scheduling": "", "run": "True",
                    "run_command": "{python} -u {filename}", "run_options": "prompt" if self.gui else "run",
                    "sizing_mode": "fixed", "thread_safe_setters": "", "title": self.title,
                    "window_size": "(1000,1000)",
                },
                "states": {"bus_sink": False, "bus_source": False, "bus_structure": None,
                           "coordinate": [8, 8], "rotation": 0, "state": "enabled"},
            },
            "blocks": self.blocks,
            "connections": self.conns,
            "metadata": {"file_format": 1, "grc_version": "3.10.12.0"},
        }
        directory = directory or EX
        directory.mkdir(parents=True, exist_ok=True)
        out = directory / f"{self.ident}.grc"
        out.write_text(yaml.safe_dump(doc, sort_keys=False, default_flow_style=None), encoding="utf-8")
        return out


def src(f: Flow) -> str:
    """The radio's receive audio: a float file on the PC, the BK4829 ADC on the radio."""
    return f.add("radio_rx", "blocks_file_source", file="rx_audio.f32", type="float", repeat="False",
                 vlen="1", offset="0", length="0", begin_tag="pmt.PMT_NIL")


def snk(f: Flow) -> str:
    """The radio's speaker: audio_sink at the DAC rate."""
    return f.add("speaker", "audio_sink", samp_rate="samp_rate", device_name="", ok_to_block="True",
                 num_inputs="1")


def nbfm_audio() -> Path:
    """Voice clean-up for flat (unfiltered) discriminator audio: DC removal,
    75 us de-emphasis, 300-3000 Hz voice band at 24 kHz, AGC, back to 48 kHz."""
    f = Flow("nbfm_audio", "NBFM voice clean-up")
    f.var("samp_rate", 48000)
    f.var("volume", 0.8)
    f.connect(
        src(f),
        f.add("dc_block", "dc_blocker_xx", type="ff", length="32", long_form="True"),
        f.add("deemph", "analog_fm_deemph", samp_rate="samp_rate", tau="75e-6"),
        f.add("voice_bpf", "band_pass_filter", type="fir_filter_fff", decim="2", interp="1", gain="1",
              samp_rate="samp_rate", low_cutoff_freq="300", high_cutoff_freq="3000", width="300",
              win="window.WIN_HAMMING", beta="6.76"),
        f.add("agc", "analog_agc_xx", type="float", rate="1e-3", reference="0.5", gain="1.0", max_gain="20"),
        f.add("upsample", "rational_resampler_xxx", type="fff", interp="2", decim="1", taps="[]", fbw="0"),
        f.add("vol", "blocks_multiply_const_vxx", type="float", const="volume", vlen="1"),
        snk(f),
    )
    return f.write()


def afsk_tones() -> Path:
    """Bell 202 (1200/2200 Hz) tone discriminator - the front end of an APRS
    demodulator: two band-pass filters, envelope detectors, compare, slice.
    The speaker gets the recovered bit stream (a clicking square wave)."""
    f = Flow("afsk_tones", "AFSK 1200 tone discriminator")
    f.var("samp_rate", 48000)
    f.var("baud", 1200)
    r = src(f)
    lp = f.add("pre_lpf", "low_pass_filter", type="fir_filter_fff", decim="4", interp="1", gain="1",
               samp_rate="samp_rate", cutoff_freq="3000", width="1000", win="window.WIN_HAMMING", beta="6.76")
    f.connect(r, lp)
    rate = "samp_rate/4"
    mark = f.add("mark_bpf", "band_pass_filter", type="fir_filter_fff", decim="1", interp="1", gain="1",
                 samp_rate=rate, low_cutoff_freq="900", high_cutoff_freq="1500", width="400",
                 win="window.WIN_HAMMING", beta="6.76")
    space = f.add("space_bpf", "band_pass_filter", type="fir_filter_fff", decim="1", interp="1", gain="1",
                  samp_rate=rate, low_cutoff_freq="1900", high_cutoff_freq="2500", width="400",
                  win="window.WIN_HAMMING", beta="6.76")
    am, asp = f.add("mark_abs", "blocks_abs_xx", type="float", vlen="1"), f.add("space_abs", "blocks_abs_xx", type="float", vlen="1")
    em = f.add("mark_env", "blocks_moving_average_xx", type="float", length="int(samp_rate/4/baud)",
               scale="1.0/int(samp_rate/4/baud)", max_iter="4000", vlen="1")
    es = f.add("space_env", "blocks_moving_average_xx", type="float", length="int(samp_rate/4/baud)",
               scale="1.0/int(samp_rate/4/baud)", max_iter="4000", vlen="1")
    d = f.add("discrim", "blocks_sub_xx", type="float", num_inputs="2", vlen="1")
    th = f.add("slicer", "blocks_threshold_ff", low="-0.02", high="0.02", init="0")
    lvl = f.add("level", "blocks_add_const_vxx", type="float", const="-0.5", vlen="1")
    gain = f.add("gain", "blocks_multiply_const_vxx", type="float", const="0.4", vlen="1")
    up = f.add("back_to_48k", "interp_fir_filter_xxx", type="fff", interp="4",
               taps="firdes.low_pass(4, samp_rate, 2400, 1200)", samp_delay="0")
    f.connect(lp, mark, am, em, (d, 0))
    f.connect(lp, space, asp, es, (d, 1))
    f.connect(d, th, lvl, gain, up, snk(f))
    return f.write()


def shift_and_mix() -> Path:
    """Rate changes and synthesis: 48k -> 32k (2/3) and -> 72k (3/2) paths,
    a 600 Hz frequency shift (multiply by a cosine), summed back at 48 kHz."""
    f = Flow("shift_and_mix", "Rational resampling and mixing")
    f.var("samp_rate", 48000)
    r = src(f)
    down = f.add("to_32k", "rational_resampler_xxx", type="fff", interp="2", decim="3", taps="[]", fbw="0")
    up = f.add("to_48k", "rational_resampler_xxx", type="fff", interp="3", decim="2", taps="[]", fbw="0")
    f.connect(r, down, up)
    lo = f.add("lo", "analog_sig_source_x", type="float", samp_rate="samp_rate", waveform="analog.GR_COS_WAVE",
               freq="600", amp="1", offset="0", phase="0", showports="False")
    mix = f.add("mixer", "blocks_multiply_xx", type="float", num_inputs="2", vlen="1")
    f.connect(r, (mix, 0))
    f.connect(lo, (mix, 1))
    tri = f.add("tri", "analog_sig_source_x", type="float", samp_rate="samp_rate", waveform="analog.GR_TRI_WAVE",
                freq="300", amp="0.1", offset="-0.05", phase="0", showports="False")
    add = f.add("mix_sum", "blocks_add_xx", type="float", num_inputs="2", vlen="1")
    f.connect(mix, (add, 0))
    f.connect(tri, (add, 1))
    out = f.add("out_sum", "blocks_add_xx", type="float", num_inputs="2", vlen="1")
    f.connect(add, (out, 0))
    f.connect(up, (out, 1))
    f.connect(out, snk(f))
    return f.write()


def filter_zoo() -> Path:
    """Exercises the remaining supported blocks, plus desktop-only blocks
    (throttle, a Qt GUI time sink) that the compiler must skip or fold."""
    f = Flow("filter_zoo", "Filter zoo", gui=True)
    f.var("samp_rate", 48000)
    f.var("cutoff", 2500)
    f.add("lpf_taps", "variable_low_pass_filter_taps", gain="1.0", samp_rate="samp_rate", cutoff_freq="cutoff",
          width="800", win="window.WIN_BLACKMAN", beta="6.76", value="")
    r = src(f)
    thr = f.add("throttle", "blocks_throttle", type="float", samples_per_second="samp_rate", vlen="1",
                ignoretag="True")
    fir = f.add("fir", "fir_filter_xxx", type="fff", decim="1", taps="lpf_taps", samp_delay="0")
    hp = f.add("hpf", "high_pass_filter", type="fir_filter_fff", decim="1", interp="1", gain="1",
               samp_rate="samp_rate", cutoff_freq="200", width="200", win="window.WIN_HANN", beta="6.76")
    notch = f.add("notch", "band_reject_filter", type="fir_filter_fff", decim="1", interp="1", gain="1",
                  samp_rate="samp_rate", low_cutoff_freq="900", high_cutoff_freq="1100", width="400",
                  win="window.WIN_KAISER", beta="5.0")
    iir = f.add("iir", "iir_filter_xxx", type="ffd", fftaps="[0.2, 0.3, 0.2]", fbtaps="[1.0, -0.5, 0.2]",
                oldstyle="False")
    sp = f.add("smooth", "single_pole_iir_filter_xx", type="float", alpha="0.3", vlen="1")
    dly = f.add("delay", "blocks_delay", type="float", delay="37", num_ports="1", vlen="1", showports="False")
    dc = f.add("dc_short", "dc_blocker_xx", type="ff", length="16", long_form="False")
    sub = f.add("diff", "blocks_sub_xx", type="float", num_inputs="2", vlen="1")
    bypass = f.add("bypassed_gain", "blocks_multiply_const_vxx", state="bypassed", type="float", const="100",
                   vlen="1")
    disabled = f.add("disabled_gain", "blocks_multiply_const_vxx", state="disabled", type="float", const="7",
                     vlen="1")
    scope = f.add("scope", "qtgui_time_sink_x", type="float", name='""', ylabel="Amplitude", yunit='""',
                  size="1024", srate="samp_rate", grid="False", autoscale="False", ymin="-1", ymax="1",
                  nconnections="1", update_time="0.10", entags="True", gui_hint="")
    f.connect(r, thr, fir, hp, notch, iir, sp, (sub, 0))
    f.connect(sp, dly, dc, (sub, 1))
    f.connect(sub, bypass, snk(f))
    f.connect(sub, scope)
    f.connect(r, disabled)
    return f.write()


def passthrough() -> Path:
    """Receive audio straight to the speaker: Ferrite's default flowgraph and the
    hardware probe (with the chip's own audio also reaching the amp, this is
    heard 6 dB louder; see README)."""
    f = Flow("passthrough", "Passthrough")
    f.var("samp_rate", 48000)
    f.connect(src(f), snk(f))
    return f.write()


def rtty_text(ident="rtty_text", title="RTTY text", baud=45.45, mark=2125, space=2295) -> Path:
    """Amateur RTTY (45.45 baud, mark 2125 Hz, space 2295 Hz) to text on the radio's screen. Each tone is mixed to
    DC (sine and cosine) and averaged over one bit, the filter matched to the bit; the two powers give soft bits,
    (mark - space) / (mark + space), that don't depend on the level."""
    f = Flow(ident, title)
    f.var("samp_rate", 48000)
    f.var("decim", 8)
    f.var("rate", "samp_rate/decim")
    f.var("baud", baud)
    f.var("mark", mark)
    f.var("space", space)
    f.var("bit", "int(round(rate/baud))")
    lp = f.add("pre_lpf", "low_pass_filter", type="fir_filter_fff", decim="decim", interp="1", gain="1",
               samp_rate="samp_rate", cutoff_freq="2700", width="1000", win="window.WIN_HAMMING", beta="6.76")
    f.connect(src(f), lp)
    power = {}
    for tone in ("mark", "space"):
        parts = []
        for part, wave in (("i", "COS"), ("q", "SIN")):
            lo = f.add(f"{tone}_{part}_lo", "analog_sig_source_x", type="float", samp_rate="rate",
                       waveform=f"analog.GR_{wave}_WAVE", freq=tone, amp="2", offset="0", phase="0", showports="False")
            mix = f.add(f"{tone}_{part}_mix", "blocks_multiply_xx", type="float", num_inputs="2", vlen="1")
            avg = f.add(f"{tone}_{part}_bit", "blocks_moving_average_xx", type="float", length="bit", scale="1.0/bit",
                        max_iter="4000", vlen="1")
            sq = f.add(f"{tone}_{part}_sq", "blocks_multiply_xx", type="float", num_inputs="2", vlen="1")
            f.connect(lp, (mix, 0))
            f.connect(lo, (mix, 1))
            f.connect(mix, avg, (sq, 0))
            f.connect(avg, (sq, 1))
            parts.append(sq)
        power[tone] = f.add(f"{tone}_power", "blocks_add_xx", type="float", num_inputs="2", vlen="1")
        f.connect(parts[0], (power[tone], 0))
        f.connect(parts[1], (power[tone], 1))
    diff = f.add("difference", "blocks_sub_xx", type="float", num_inputs="2", vlen="1")
    total = f.add("total", "blocks_add_xx", type="float", num_inputs="2", vlen="1")
    for k, tone in enumerate(("mark", "space")):
        f.connect(power[tone], (diff, k))
        f.connect(power[tone], (total, k))
    floor = f.add("floor", "blocks_add_const_vxx", type="float", const="1e-6", vlen="1")
    soft = f.add("soft_bits", "blocks_divide_xx", type="float", num_inputs="2", vlen="1")
    f.connect(diff, (soft, 0))
    f.connect(total, floor, (soft, 1))
    f.connect(soft, f.add("screen", "grrt_rtty_text_sink", samp_rate="rate", baud="baud", quality="0.75", usos="True"))
    return f.write()


def rtty75_text() -> Path:
    """RTTY at 75 baud with an 850 Hz shift: only the numbers differ. Made to be a plugin."""
    return rtty_text("rtty75_text", "RTTY 75 text", 75, 1275, 2125)


def cw_text() -> Path:
    """Morse on a 700 Hz tone (Ferrite's CW pitch on HF; about 570 to 830 Hz is heard) to text on the radio's screen:
    the tone mixed to DC, low-passed, and its power averaged over 16 ms."""
    f = Flow("cw_text", "CW text")
    f.var("samp_rate", 48000)
    f.var("rate", "samp_rate/16")
    f.var("tone", 700)
    f.var("half_bw", 130)
    lp = f.add("pre_lpf", "low_pass_filter", type="fir_filter_fff", decim="16", interp="1", gain="1",
               samp_rate="samp_rate", cutoff_freq="1000", width="1000", win="window.WIN_HAMMING", beta="6.76")
    f.connect(src(f), lp)
    power = f.add("power", "blocks_add_xx", type="float", num_inputs="2", vlen="1")
    for k, (part, wave) in enumerate((("i", "COS"), ("q", "SIN"))):
        lo = f.add(f"{part}_lo", "analog_sig_source_x", type="float", samp_rate="rate", waveform=f"analog.GR_{wave}_WAVE",
                   freq="tone", amp="2", offset="0", phase="0", showports="False")
        mix = f.add(f"{part}_mix", "blocks_multiply_xx", type="float", num_inputs="2", vlen="1")
        flt = f.add(f"{part}_lpf", "low_pass_filter", type="fir_filter_fff", decim="6", interp="1", gain="1",
                    samp_rate="rate", cutoff_freq="half_bw", width="100", win="window.WIN_HAMMING", beta="6.76")
        sq = f.add(f"{part}_sq", "blocks_multiply_xx", type="float", num_inputs="2", vlen="1")
        f.connect(lp, (mix, 0))
        f.connect(lo, (mix, 1))
        f.connect(mix, flt, (sq, 0))
        f.connect(flt, (sq, 1))
        f.connect(sq, (power, k))
    avg = f.add("smooth", "blocks_moving_average_xx", type="float", length="8", scale="1.0/8", max_iter="4000", vlen="1")
    f.connect(power, avg, f.add("screen", "grrt_cw_text_sink", samp_rate="rate/6", quality="0.75", min_wpm="5", max_wpm="45"))
    return f.write()



def psk31_text(ident="psk31_text", title="PSK31 text", baud=31.25, width=80) -> Path:
    """PSK31 near 1000 Hz (within about 40 Hz: the receiver finds it) to text on the radio's screen: the tone mixed to
    DC and filtered, 16 samples a bit. The text sink does the rest: frequency, timing, bits, Varicode."""
    f = Flow(ident, title)
    f.var("samp_rate", 48000)
    f.var("rate", "samp_rate/16")
    f.var("tone", 1000)
    f.var("baud", baud)
    f.var("half_bw", width)
    lp = f.add("pre_lpf", "low_pass_filter", type="fir_filter_fff", decim="16", interp="1", gain="1",
               samp_rate="samp_rate", cutoff_freq="1250", width="1000", win="window.WIN_HAMMING", beta="6.76")
    f.connect(src(f), lp)
    snk = f.add("screen", "grrt_psk_text_sink", samp_rate="rate/6", baud="baud", quality="0.5")
    for k, (part, wave) in enumerate((("i", "COS"), ("q", "SIN"))):
        lo = f.add(f"{part}_lo", "analog_sig_source_x", type="float", samp_rate="rate", waveform=f"analog.GR_{wave}_WAVE",
                   freq="tone", amp="2" if part == "i" else "-2", offset="0", phase="0", showports="False")
        mix = f.add(f"{part}_mix", "blocks_multiply_xx", type="float", num_inputs="2", vlen="1")
        flt = f.add(f"{part}_lpf", "low_pass_filter", type="fir_filter_fff", decim="6", interp="1", gain="1",
                    samp_rate="rate", cutoff_freq="half_bw", width="100", win="window.WIN_HAMMING", beta="6.76")
        f.connect(lp, (mix, 0))
        f.connect(lo, (mix, 1))
        f.connect(mix, flt, (snk, k))
    return f.write()


if __name__ == "__main__":
    for fn in (nbfm_audio, afsk_tones, shift_and_mix, filter_zoo, passthrough, rtty_text, rtty75_text, cw_text, psk31_text):
        print("wrote", fn())
