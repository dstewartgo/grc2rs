# grc2rs: GNU Radio flowgraphs on an unmodified handheld

**Experimental.** Draw a text decoder (RTTY, CW, PSK31) in GNU Radio Companion, turn it into a file of about 1 KB, send
it to a Radtel RT-950 Pro over the cable, and read the text on its screen. Receive only. The radio needs Ferrite with
the changes in [`ferrite/`](ferrite/README.md), which are not part of any Ferrite release. Not affiliated with Ferrite,
Radtel or GNU Radio. Written with an AI assistant (Claude Code).

Compile GNU Radio Companion (`.grc`) flowgraphs into allocation-free `no_std`
Rust that can run inside the DSP task of [Ferrite](https://github.com/FerriteFW/ferrite)
on a stock **Radtel RT-950 Pro** (AT32F403A Cortex-M4F; BK4829 audio on
ADC1/PA2 in and DAC1/PA4 out, both at 48 kHz).

The radio has no I/Q path. Its MCU sees demodulated audio from the BK4829
(FM, or flat discriminator audio once the BK4829's AF filters are switched off
via `REG_2B`). So flowgraphs here process **real audio-rate samples**: the
"radio source" is receive audio and the "radio sink" is the speaker.

```
 .grc ──► grc2rs (Python, on the PC) ──► flowgraph.rs ──► Ferrite DSP task (radio)
                     │                        │
                     │                        ├─► PC harness ──► compare with numpy models
                     │                        │                  and real GNU Radio
                     │                        └─► thumbv7em build linked against Ferrite's
                     │                            memory map (flash/RAM sizes)
                     └─► check: rates, frame sizes, RAM, CPU estimate
```

## Layout

| Path | What |
|---|---|
| `grc2rs/` | The compiler (Python). `python -m grc2rs check|build|test` |
| `runtime/` | `grrt`: the `no_std` block library the generated code uses |
| `harness/` | PC binary: streams a raw f32 file through a generated flowgraph |
| `target-check/` | Links a generated flowgraph for `thumbv7em-none-eabihf` with Ferrite's memory map |
| `gr-grrt/` | The text display blocks for GNU Radio Companion |
| `ferrite/` | The changes to Ferrite, as a patch |
| `examples/` | Example flowgraphs (open them in GNU Radio Companion) |
| `grc2rs/tests/` | End-to-end tests and the GNU Radio behaviour probes |

## Using it

Requirements: Python 3.10+ with `pyyaml numpy scipy`, Rust (`rustup target add
thumbv7em-none-eabihf`) and, for ground-truth comparisons, GNU Radio 3.10
(radioconda works; set `GRC2RS_GR_PYTHON` if it is not in `~/radioconda`).

```sh
cd grc2rs
python -m grc2rs check ../examples/nbfm_audio.grc           # analyse
python -m grc2rs build ../examples/nbfm_audio.grc -o fg.rs --target   # generate Rust (+ radio build size)
python -m grc2rs test  ../examples/nbfm_audio.grc           # run on the PC and compare
python -m unittest discover -s tests -v                     # whole suite
```

In a flowgraph, use **`audio_source`** or a float **`blocks_file_source`** for
the radio's receive audio, and **`audio_sink`** or a float **`blocks_file_sink`**
for the speaker. The same `.grc` runs unchanged in GNU Radio on the desktop.
Throttles are treated as wires, bypassed blocks as wires, Qt GUI displays are
dropped, and branches that don't reach the speaker are not compiled.

### Flowgraphs that end in text

A flowgraph can end in **RTTY Text Display** (`grrt_rtty_text_sink`) instead: it decodes RTTY from soft bits and gives
characters for the radio's screen, not samples. `gr-grrt/install.py`, run with GNU Radio's Python, adds the block to
GNU Radio Companion, where it prints to the console. Its receiver is written twice, in `runtime/src/text.rs` and
`gr-grrt/python/grrt/rtty.py`; `grc2rs test` compares the samples reaching it with GNU Radio's, and both receivers'
text. `examples/rtty_text.grc` is the whole decoder; `examples/rtty_test.wav` is 25 s of RTTY to play at it.

**CW Text Display** (`grrt_cw_text_sink`) does the same for Morse, 5 to 45 wpm, from the power of a keyed tone
(`runtime/src/cw.rs`, `gr-grrt/python/grrt/cw.py`; `examples/cw_text.grc`, `examples/cw_test.wav`).

**PSK Text Display** (`grrt_psk_text_sink`) does it for PSK31 (and PSK63: other numbers in the `.grc`) from the signal's
I and Q, 8 to 16 samples a bit. It finds the signal within 1.28 of the baud (40 Hz) and follows it
(`runtime/src/psk.rs`, `gr-grrt/python/grrt/psk.py`; `examples/psk31_text.grc`, `examples/psk31_test.wav`).

### Plugins: flowgraphs as data (experimental)

`python -m grc2rs plugin FLOW.grc` writes a flowgraph that ends in text as a small file (`.fgp`) instead of Rust:
which blocks, their settings, filter taps and connections. It holds no code. `runtime/src/plugin.rs` describes the
format, checks a file completely before running it (CRC, settings, connections, memory, estimated time), and runs it
with the blocks already in the firmware. The format has its own version, so a file isn't tied to one firmware build.

`tests/test_plugin.py` (from `grc2rs/`): every example gives the same samples, bit for bit, as its compiled version;
damaged files are refused or run, without a crash. RTTY is an 880-byte file and CW 1,008. A plugin can only use blocks
the firmware has: a new kind of decoder still needs new firmware. `examples/rtty75_text.grc` (75 baud, 850 Hz shift;
`rtty75_test.wav`) is one made to be a plugin.

The radio needs an experimental Ferrite build with the changes in [`ferrite/`](ferrite/README.md). It holds eight plugins
and has no decoder built in. From the Ferrite checkout:
`python tools/ferrite_link.py PORT plugin-send FILE.fgp`, then MENU 0 3 9 on the radio, and MENU for the list. All four
text plugins have decoded their test recordings off the air, with a wrong or missing character now and then. None has
been tried on real HF signals. Of each 8 ms, RTTY takes 1.6 ms, PSK31 1.1 and CW 0.9. The build turns the receiver's
noise gate off while Text modes is open: with it on, CW came out garbled.

## Supported blocks (v0: float streams, vlen 1)

Filters: `fir_filter_xxx` (fff), `interp_fir_filter_xxx` (fff),
`low_pass_filter` / `high_pass_filter` / `band_pass_filter` /
`band_reject_filter` (fir or interp, fff), `rational_resampler_xxx` (fff),
`iir_filter_xxx` (ffd), `single_pole_iir_filter_xx`, `dc_blocker_xx` (ff),
`analog_fm_deemph`, `blocks_moving_average_xx`.
Maths and logic: `blocks_add_xx`, `blocks_sub_xx`, `blocks_multiply_xx`,
`blocks_multiply_const_vxx`, `blocks_add_const_vxx`, `blocks_abs_xx`,
`blocks_threshold_ff`, `blocks_delay`, `analog_agc_xx`.
Sources: `analog_sig_source_x` (all six waveforms).
Variables: `variable`, `parameter`, `variable_*_filter_taps`, `import`
(math, numpy, gnuradio), and `firdes.*` / `window.*` in any expression. Qt GUI
widgets such as `qtgui_range` are read as constants (their default value).
That path hasn't been checked against GNU Radio yet.

## How it stays faithful to GNU Radio

* `firdes` and the default resampler filter are reimplemented and checked
  against GNU Radio 3.10.12 (differences under 3e-8, i.e. float rounding).
* Block behaviour was **measured** in GNU Radio rather than assumed
  (`tests/gr_probe_blocks.py`, `tests/gr_fir_impulse.py`): DC-blocker
  structure, signal-source phase accumulator and waveforms, AGC update, IIR
  sign conventions, and FIR/resampler start-up alignment.
* **One deliberate difference:** GNU Radio's rational resampler does not
  zero-fill its history, so its first output needs input samples that haven't
  arrived yet when frames are fixed size. The firmware emits GNU Radio's exact
  sequence behind `floor((ntaps_per_branch-1)*interp/decim)` leading zeros. When
  branches with different delays merge, the compiler inserts alignment delays,
  so the output is still GNU Radio's, shifted by a constant that `grc2rs check`
  reports and the harness removes before comparing.
* `grc2rs test` passes only if the firmware output matches both the numpy
  models and real GNU Radio within 1e-4 of max(1, peak). A planted AGC bug
  produced errors of 3.5, so the check does catch mistakes.

Current results: all examples and test cases match GNU Radio. Typical worst-case
errors are 1e-8 to 2e-5 (float32 rounding plus GNU Radio's fixed-point sine
table).

## Frames, memory and CPU

Every block runs once per fixed frame: by default ~8 ms, which is 384 samples at
48 kHz, the same as Ferrite's ADC DMA half-buffer. Frame sizes are chosen so
every rate change divides evenly (`--frame` overrides; the compiler suggests
valid sizes). All buffers and filter state are static, and the whole
flowgraph is a `const fn`-constructed struct that can live in a `static`.

`check` prints static RAM and a CPU **estimate**: multiply-accumulates per second
at 4 cycles/MAC against 120 MHz. This is an estimate, not a measurement; real
cycle counts need the radio (or an emulator). For scale: `nbfm_audio` is
~12 KB RAM and an estimated 39% of the CPU. It links into ~23 KB of flash on the
Cortex-M4F build.

## Not done yet / next steps

1. **Real HF signals**: the text plugins have only been tried with recordings sent over FM.
2. **The speaker**: a flowgraph that ends in `audio_sink` compiles and is tested on the PC, but the Ferrite changes here
   run only those that end in text.
3. **Performance**: CMSIS-DSP-style FIR kernels, f32 instead of f64 IIR where
   accuracy allows, and putting the flowgraph state in `.bss` with a runtime
   `init()` (it currently sits in `.data`, so the initial image costs flash).
4. **More blocks**: byte/bit streams (`binary_slicer_fb`), `symbol_sync` / clock
   recovery, `quadrature_demod` on complex-from-real paths, `freq_xlating_fir_filter`
   (fcf), and the packet blocks needed for an APRS or M17 receiver.
5. **Runtime knobs**: map `qtgui_range` variables to radio controls (volume knob,
   menu) instead of freezing them at compile time.

## Licence

- **What runs on the radio** (`runtime/`), and everything else not named below: MIT or Apache-2.0, at your choice
  ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)).
- **The compiler** (`grc2rs/`), which runs only on the PC: GPL-3.0-or-later ([LICENSE](grc2rs/LICENSE)). Its filter
  design (`firdes.py`) closely follows GNU Radio's, which is under that licence. None of it goes into the firmware or
  the plugin files: they hold the filter taps it works out.
- **The patch** in `ferrite/`: it holds parts of Ferrite and is under Ferrite's own licence, PolyForm Noncommercial
  1.0.0.
