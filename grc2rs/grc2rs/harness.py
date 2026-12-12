"""Build and run generated code: PC harness, radio-target build, comparisons."""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
HARNESS = REPO / "harness"
TARGET_CHECK = REPO / "target-check"
THUMB = "thumbv7em-none-eabihf"


EXE = ".exe" if sys.platform == "win32" else ""


def _cargo() -> str:
    c = shutil.which("cargo")
    if c:
        return c
    c = Path.home() / ".cargo" / "bin" / f"cargo{EXE}"
    if c.exists():
        return str(c)
    raise RuntimeError("cargo not found: install Rust from https://rustup.rs")


def _write_if_changed(path: Path, text: str) -> None:
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


def _cargo_build(args: list[str]) -> None:
    r = subprocess.run([_cargo(), "build", "--release", "--quiet", *args], cwd=REPO, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"cargo build failed:\n{r.stderr[-6000:]}")


def build_and_run_pc(rust_src: str, in_file: Path, out_file: Path) -> dict:
    _write_if_changed(HARNESS / "src" / "generated.rs", rust_src)
    _cargo_build(["-p", "grc2rs-harness", "--bin", "grc2rs-harness"])
    return _run_pc("grc2rs-harness", in_file, out_file)


def build_and_run_text(rust_src: str, in_file: Path, out_file: Path) -> dict:
    """A flowgraph ending in text: its characters go to `out_file`."""
    _write_if_changed(HARNESS / "src" / "generated_text.rs", rust_src)
    _cargo_build(["-p", "grc2rs-harness", "--bin", "grc2rs-harness-text", "--features", "text"])
    return _run_pc("grc2rs-harness-text", in_file, out_file)


def plugin_exe() -> Path:
    """The program that runs plugin files: the same one for every flowgraph."""
    _cargo_build(["-p", "grc2rs-harness", "--bin", "grc2rs-harness-plugin"])
    return REPO / "target" / "release" / f"grc2rs-harness-plugin{EXE}"


def run_plugin(exe: Path, *args) -> dict:
    """Its report; with `error` when it refused the file."""
    r = subprocess.run([str(exe), *map(str, args)], capture_output=True, text=True, timeout=600)
    if r.returncode not in (0, 1) or not r.stdout.strip():
        raise RuntimeError(f"plugin harness failed (exit {r.returncode}):\n{r.stdout}\n{r.stderr}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def _run_pc(name: str, in_file: Path, out_file: Path) -> dict:
    exe = REPO / "target" / "release" / f"{name}{EXE}"
    r = subprocess.run([str(exe), str(in_file), str(out_file)], capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"harness failed (exit {r.returncode}):\n{r.stdout}\n{r.stderr}")
    return json.loads(r.stdout.strip().splitlines()[-1])


@dataclass
class TargetSize:
    text: int
    rodata: int
    data: int
    bss: int

    @property
    def flash(self) -> int:
        return self.text + self.rodata + self.data

    @property
    def ram(self) -> int:
        return self.data + self.bss


def _elf32_sections(path: Path) -> dict[str, int]:
    b = path.read_bytes()
    if b[:4] != b"\x7fELF" or b[4] != 1:
        raise RuntimeError(f"{path} is not an ELF32 file")
    e_shoff, = struct.unpack_from("<I", b, 0x20)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", b, 0x2E)
    secs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        name, _typ, _flags, _addr, s_off, size = struct.unpack_from("<IIIIII", b, off)
        secs.append((name, s_off, size))
    _, str_off, _ = secs[e_shstrndx]

    def nm(o: int) -> str:
        end = b.index(b"\0", str_off + o)
        return b[str_off + o:end].decode()
    return {nm(n): size for n, _, size in secs}


def build_target(rust_src: str) -> TargetSize:
    _write_if_changed(TARGET_CHECK / "src" / "generated.rs", rust_src)
    try:
        _cargo_build(["-p", "grc2rs-target-check", "--target", THUMB])
    except RuntimeError as e:
        msg = str(e)
        if "will not fit" in msg or "overflowed" in msg:
            raise RuntimeError("the flowgraph does not fit the radio's memory map:\n" + msg) from e
        raise
    elf = REPO / "target" / THUMB / "release" / "grc2rs-target-check"
    s = _elf32_sections(elf)
    return TargetSize(text=s.get(".text", 0) + s.get(".vector_table", 0), rodata=s.get(".rodata", 0),
                      data=s.get(".data", 0), bss=s.get(".bss", 0))


# ---------------------------------------------------------------------------
# Test signals and comparison
# ---------------------------------------------------------------------------

def test_signal(rate: float, seconds: float, seed: int = 1) -> np.ndarray:
    """Broadband, deterministic test input in [-1, 1]: a full-band chirp, two
    tones, noise, a DC step, a silent gap and an impulse."""
    rng = np.random.default_rng(seed)
    n = int(rate * seconds)
    t = np.arange(n) / rate
    f0, f1 = 20.0, 0.45 * rate
    chirp = np.sin(2 * np.pi * (f0 * t + (f1 - f0) / (2 * seconds) * t * t))
    x = 0.35 * chirp + 0.2 * np.sin(2 * np.pi * 1000 * t) + 0.1 * np.sin(2 * np.pi * 2200 * t + 0.3)
    x += 0.1 * rng.standard_normal(n)
    x[n // 2:] += 0.15  # DC step
    gap = slice(int(0.6 * n), int(0.65 * n))
    x[gap] = 0.0
    x[int(0.7 * n)] = 1.0
    return np.clip(x, -1, 1).astype(np.float32)


@dataclass
class Comparison:
    name: str
    n: int
    max_abs: float
    rel_rms: float
    peak: float
    ok: bool
    detail: str = ""

    def line(self) -> str:
        verdict = "PASS" if self.ok else "FAIL"
        return (f"{verdict}  vs {self.name:10s} {self.n:8d} samples  max|err| {self.max_abs:.3g}  "
                f"rel RMS err {self.rel_rms:.3g}  (peak {self.peak:.3g}){'  ' + self.detail if self.detail else ''}")


def compare(name: str, fw: np.ndarray, ref: np.ndarray, lead: int | None, tol: float = 1e-4) -> Comparison:
    if lead is None:
        return Comparison(name, 0, float("nan"), float("nan"), float("nan"), False,
                          "not comparable sample by sample (see warnings)")
    a = fw[lead:].astype(np.float64)
    b = ref.astype(np.float64)
    n = min(len(a), len(b))
    if n == 0:
        return Comparison(name, 0, float("nan"), float("nan"), float("nan"), False, "no overlapping samples")
    a, b = a[:n], b[:n]
    err = a - b
    peak = float(np.max(np.abs(b))) if n else 0.0
    max_abs = float(np.max(np.abs(err)))
    ref_rms = float(np.sqrt(np.mean(b * b))) or 1.0
    rel = float(np.sqrt(np.mean(err * err)) / ref_rms)
    ok = max_abs <= tol * max(1.0, peak)
    detail = ""
    if not ok:
        i = int(np.argmax(np.abs(err)))
        detail = f"worst at sample {i}: firmware {a[i]:.6g}, reference {b[i]:.6g}"
    return Comparison(name, n, max_abs, rel, peak, ok, detail)
