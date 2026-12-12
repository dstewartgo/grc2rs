"""grc2rs: compile GNU Radio Companion flowgraphs into no_std Rust for the radio.

  python -m grc2rs check FLOW.grc            what it compiles to, rates, RAM/CPU estimate
  python -m grc2rs build FLOW.grc -o fg.rs   write the generated Rust module
  python -m grc2rs plugin FLOW.grc           write it as data instead: a plugin file, run by blocks
                                             already in the firmware (flowgraphs that end in text)
  python -m grc2rs test  FLOW.grc            build + run on the PC, compare with numpy
                                             models and real GNU Radio, build for the radio
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

from . import codegen, cwgen, graph, harness, plugin, pskgen, reference, rttygen
from .grc import GrcError, load


TEST_TEXT = "CQ CQ DE TEST 599 001, 73?"


def _text_signal(p, path):
    if p.sink.text["kind"] == "cw":
        return cwgen.signal(TEST_TEXT, float(p.in_rate), snr_db=10)
    if p.sink.text["kind"] == "psk":
        return pskgen.signal(TEST_TEXT, float(p.in_rate), p.sink.text["baud"], snr_db=10)
    tones = {}
    for name in ("mark", "space"):  # the flowgraph's own variables, when it has them
        try:
            tones[name] = float(load(path).eval(name, name))
        except GrcError:
            pass
    return rttygen.signal(TEST_TEXT, float(p.in_rate), p.sink.text["baud"], snr_db=10, **tones)


def _plan(args) -> tuple[Path, graph.Plan]:
    path = Path(args.grc)
    g = load(path)
    return path, graph.plan(g, frame_in=args.frame, in_rate=args.in_rate)


def cmd_check(args) -> int:
    _, p = _plan(args)
    print("\n".join(codegen.summary_lines(p)))
    return 0


def cmd_build(args) -> int:
    path, p = _plan(args)
    src = codegen.generate(p, path)
    out = Path(args.output) if args.output else path.with_suffix(".rs")
    out.write_text(src, encoding="utf-8")
    print("\n".join(codegen.summary_lines(p)))
    print(f"wrote {out}")
    if args.target:
        _report_target(harness.build_target(src))
    return 0


def cmd_plugin(args) -> int:
    path, p = _plan(args)
    data = plugin.build(p, args.name)
    out = Path(args.output) if args.output else path.with_suffix(".fgp")
    out.write_bytes(data)
    print("\n".join(codegen.summary_lines(p)))
    print(f"wrote {out}: {len(data)} bytes, named \"{plugin.screen_name(args.name or p.title)}\"")
    return 0


def _report_target(sz: harness.TargetSize) -> None:
    print(f"radio build ({harness.THUMB}): flash {sz.flash} bytes (.text {sz.text}, .rodata {sz.rodata}, "
          f".data {sz.data}); RAM {sz.ram} bytes (.data {sz.data}, .bss {sz.bss})  [linked against Ferrite's map]")


def cmd_test(args) -> int:
    path, p = _plan(args)
    print("\n".join(codegen.summary_lines(p)))
    src = codegen.generate(p, path)
    tap = codegen.generate(p, path, tap=True)
    work = Path(args.keep) if args.keep else Path(tempfile.mkdtemp(prefix="grc2rs_"))
    work.mkdir(parents=True, exist_ok=True)
    in_file, fw_file, gr_file = work / "input.f32", work / "firmware.f32", work / "gnuradio.f32"

    x = harness.test_signal(float(p.in_rate), args.seconds)
    if p.sink.text:
        x = np.concatenate([x, _text_signal(p, path)])
    x.tofile(in_file)
    stats = harness.build_and_run_pc(tap, in_file, fw_file)
    fw = np.fromfile(fw_file, dtype="<f4")
    us = stats["ns_per_frame"] / 1000
    print(f"\nPC run: {stats['frames']} frames, {len(fw)} output samples, {us:.2f} us/frame on this PC")

    lead = p.sink_lead
    # Compare over the frames the firmware actually processed.
    x_used = x[: stats["in_samples"]]
    results = [harness.compare("numpy", fw, reference.simulate_numpy(p, x_used), lead, args.tol)]

    if not args.no_gnuradio:
        py = reference.find_gnuradio_python()
        if py is None:
            print("GNU Radio not found (set GRC2RS_GR_PYTHON); skipping the GNU Radio comparison")
        else:
            x_used.tofile(in_file)
            gr = reference.run_gnuradio(path, in_file, gr_file, work, py)
            results.append(harness.compare("GNU Radio", fw, gr, lead, args.tol))

    print()
    for r in results:
        print(r.line())

    ok = all(r.ok for r in results)
    if p.sink.text:
        x_used.tofile(in_file)
        ts = harness.build_and_run_text(src, in_file, work / "firmware.txt")
        got = (work / "firmware.txt").read_bytes().decode("ascii")
        sys.path.insert(0, str(harness.REPO / "gr-grrt" / "python"))
        from grrt.cw import CwReceiver
        from grrt.psk import PskReceiver
        from grrt.rtty import RttyReceiver
        rx = {"cw": CwReceiver, "psk": PskReceiver, "rtty": RttyReceiver}[p.sink.text["kind"]]
        taps = [fw]
        for port in range(1, p.sink.n_in):
            harness.build_and_run_pc(codegen.generate(p, path, tap=True, port=port), in_file, work / "port.f32")
            taps.append(np.fromfile(work / "port.f32", dtype="<f4"))
        want = rx(**{k: v for k, v in p.sink.text.items() if k != "kind"}).feed(*taps)
        same, sent = got == want, TEST_TEXT in got
        ok = ok and same and sent
        print(f"{'PASS' if same else 'FAIL'}  text vs the GNU Radio block's decoder")
        print(f"{'PASS' if sent else 'FAIL'}  text vs what was sent: {got!r}")
        print(f"flowgraph state on this PC: {ts['state_bytes']} bytes")

    if not args.no_target:
        _report_target(harness.build_target(src))
    print(f"\nfiles in {work}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="grc2rs", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("grc", help="GNU Radio Companion flowgraph (.grc)")
        sp.add_argument("--frame", type=int, help="input samples per frame (default: ~8 ms, like Ferrite's DSP task)")
        sp.add_argument("--in-rate", type=float, help="input sample rate in Hz when the source does not state one")

    sp = sub.add_parser("check", help="analyse a flowgraph")
    common(sp)
    sp.set_defaults(fn=cmd_check)

    sp = sub.add_parser("build", help="generate Rust")
    common(sp)
    sp.add_argument("-o", "--output", help="output .rs path (default: next to the .grc)")
    sp.add_argument("--target", action="store_true", help=f"also build for {harness.THUMB} and report size")
    sp.set_defaults(fn=cmd_build)

    sp = sub.add_parser("plugin", help="write a plugin file")
    common(sp)
    sp.add_argument("-o", "--output", help="output .fgp path (default: next to the .grc)")
    sp.add_argument("--name", help="its name on the radio (default: the flowgraph's title)")
    sp.set_defaults(fn=cmd_plugin)

    sp = sub.add_parser("test", help="generate, run and compare against references")
    common(sp)
    sp.add_argument("--seconds", type=float, default=2.0, help="length of the test signal")
    sp.add_argument("--tol", type=float, default=1e-4, help="max |error| allowed, relative to max(1, peak)")
    sp.add_argument("--no-gnuradio", action="store_true", help="skip the real GNU Radio comparison")
    sp.add_argument("--no-target", action="store_true", help=f"skip the {harness.THUMB} build")
    sp.add_argument("--keep", help="directory for the input/output sample files")
    sp.set_defaults(fn=cmd_test)

    args = ap.parse_args(argv)
    try:
        return args.fn(args)
    except GrcError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
