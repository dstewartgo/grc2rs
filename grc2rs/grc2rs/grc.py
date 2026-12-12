"""Load a GNU Radio Companion (.grc, file_format 1) file and evaluate its parameters.

GRC stores most parameter values as Python expression strings that refer to
variable blocks (``samp_rate``), ``firdes``, ``window`` and the like. We evaluate
them here, at compile time, in a namespace that mirrors the GNU Radio names
used in typical flowgraphs. The .grc file is trusted input (it is the user's own
design), the same trust level GNU Radio Companion itself gives it.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from . import firdes as _fd


class GrcError(Exception):
    pass


@dataclass
class RawBlock:
    name: str
    grc_id: str
    params: dict[str, Any]
    state: str  # enabled | disabled | bypassed


@dataclass
class RawGraph:
    path: Path
    title: str
    blocks: dict[str, RawBlock]
    # (src_block, src_port, dst_block, dst_port)
    connections: list[tuple[str, int, str, int]]
    variables: dict[str, Any] = field(default_factory=dict)
    namespace: dict[str, Any] = field(default_factory=dict)

    def eval(self, expr: Any, what: str = "parameter") -> Any:
        """Evaluate a GRC expression string against the flowgraph's variables."""
        if not isinstance(expr, str):
            return expr
        src = expr.strip()
        if src == "":
            raise GrcError(f"{what} is empty")
        try:
            return eval(src, self.namespace, dict(self.variables))  # noqa: S307 - trusted .grc
        except Exception as e:  # pragma: no cover - message path
            raise GrcError(f"cannot evaluate {what} = {expr!r}: {e}") from e


class _FilterNs:
    firdes = _fd.firdes


class _AnalogNs:
    GR_CONST_WAVE = 100
    GR_SIN_WAVE = 101
    GR_COS_WAVE = 102
    GR_SQR_WAVE = 103
    GR_TRI_WAVE = 104
    GR_SAW_WAVE = 105


class _GrNs:
    filter = _FilterNs
    analog = _AnalogNs


def _base_namespace() -> dict[str, Any]:
    import numpy

    ns: dict[str, Any] = {"__builtins__": __builtins__}
    ns.update(
        math=math, cmath=cmath, numpy=numpy, np=numpy, pi=math.pi,
        firdes=_fd.firdes, window=_fd.window, filter=_FilterNs, analog=_AnalogNs,
        gnuradio=_GrNs,
    )
    return ns


# Variable-like blocks whose value is a constant at compile time.
_VARIABLE_VALUE_PARAM = {
    "variable": "value",
    "parameter": "value",
    "qtgui_range": "value",
    "qtgui_entry": "value",
    "qtgui_check_box": "value",
    "qtgui_push_button": "value",
    "qtgui_chooser": "value",
    "variable_qtgui_range": "value",
}

_TAPS_VARIABLES = {
    "variable_low_pass_filter_taps": lambda g, p: _fd.firdes.low_pass(
        g.eval(p.get("gain", "1.0")), g.eval(p["samp_rate"]), g.eval(p["cutoff_freq"]),
        g.eval(p["width"]), g.eval(p.get("win", "window.WIN_HAMMING")), g.eval(p.get("beta", "6.76"))),
    "variable_high_pass_filter_taps": lambda g, p: _fd.firdes.high_pass(
        g.eval(p.get("gain", "1.0")), g.eval(p["samp_rate"]), g.eval(p["cutoff_freq"]),
        g.eval(p["width"]), g.eval(p.get("win", "window.WIN_HAMMING")), g.eval(p.get("beta", "6.76"))),
    "variable_band_pass_filter_taps": lambda g, p: _fd.firdes.band_pass(
        g.eval(p.get("gain", "1.0")), g.eval(p["samp_rate"]), g.eval(p["low_cutoff_freq"]),
        g.eval(p["high_cutoff_freq"]), g.eval(p["width"]), g.eval(p.get("win", "window.WIN_HAMMING")),
        g.eval(p.get("beta", "6.76"))),
    "variable_band_reject_filter_taps": lambda g, p: _fd.firdes.band_reject(
        g.eval(p.get("gain", "1.0")), g.eval(p["samp_rate"]), g.eval(p["low_cutoff_freq"]),
        g.eval(p["high_cutoff_freq"]), g.eval(p["width"]), g.eval(p.get("win", "window.WIN_HAMMING")),
        g.eval(p.get("beta", "6.76"))),
}

VARIABLE_BLOCK_IDS = set(_VARIABLE_VALUE_PARAM) | set(_TAPS_VARIABLES) | {"import", "options"}

# Python modules a .grc "import" block may name; our namespace already provides them.
_KNOWN_IMPORTS = ("math", "cmath", "numpy", "gnuradio", "pmt")


def _check_imports(block: RawBlock) -> None:
    text = str(block.params.get("imports", ""))
    for line in text.replace(";", "\n").splitlines():
        line = line.strip()
        if not line:
            continue
        words = line.replace(",", " ").split()
        mod = words[1] if words[0] in ("import", "from") and len(words) > 1 else ""
        if not mod.split(".")[0] in _KNOWN_IMPORTS:
            raise GrcError(f"import block {block.name}: '{line}' is not supported (only {', '.join(_KNOWN_IMPORTS)})")


def load(path: str | Path) -> RawGraph:
    path = Path(path)
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise GrcError(f"{path}: not valid YAML: {e}") from e
    if not isinstance(doc, dict) or "blocks" not in doc:
        raise GrcError(f"{path}: not a GRC file_format 1 flowgraph (GNU Radio 3.8+)")
    fmt = (doc.get("metadata") or {}).get("file_format")
    if fmt not in (1, None):
        raise GrcError(f"{path}: unsupported GRC file_format {fmt}")

    opts = (doc.get("options") or {}).get("parameters") or {}
    title = str(opts.get("title") or opts.get("id") or path.stem)

    blocks: dict[str, RawBlock] = {}
    for b in doc.get("blocks") or []:
        states = b.get("states") or {}
        blocks[b["name"]] = RawBlock(
            name=b["name"], grc_id=b["id"], params=dict(b.get("parameters") or {}),
            state=str(states.get("state", "enabled")),
        )

    conns: list[tuple[str, int, str, int]] = []
    for c in doc.get("connections") or []:
        if len(c) != 4:
            raise GrcError(f"{path}: malformed connection {c!r}")
        s, sp, d, dp = c
        if not str(sp).isdigit() or not str(dp).isdigit():
            raise GrcError(f"{path}: message connections ({s}:{sp} -> {d}:{dp}) are not supported")
        conns.append((s, int(sp), d, int(dp)))

    g = RawGraph(path=path, title=title, blocks=blocks, connections=conns, namespace=_base_namespace())
    _evaluate_variables(g)
    return g


def _evaluate_variables(g: RawGraph) -> None:
    pending = []
    for b in g.blocks.values():
        if b.state == "disabled":
            continue
        if b.grc_id == "import":
            _check_imports(b)
        elif b.grc_id in _VARIABLE_VALUE_PARAM or b.grc_id in _TAPS_VARIABLES:
            pending.append(b)
    # Variables may depend on each other in any order: iterate to a fixed point.
    while pending:
        progressed = []
        errors: dict[str, str] = {}
        for b in pending:
            try:
                if b.grc_id in _TAPS_VARIABLES:
                    val = _TAPS_VARIABLES[b.grc_id](g, b.params)
                else:
                    val = g.eval(b.params.get(_VARIABLE_VALUE_PARAM[b.grc_id], ""), f"{b.name}.value")
            except GrcError as e:
                errors[b.name] = str(e)
                continue
            g.variables[b.name] = val
            progressed.append(b)
        if not progressed:
            detail = "; ".join(f"{k}: {v}" for k, v in errors.items())
            raise GrcError(f"cannot evaluate variables: {detail}")
        pending = [b for b in pending if b not in progressed]


def to_float_list(v: Any, what: str) -> list[float]:
    try:
        out = [float(x) for x in v]
    except TypeError:
        out = [float(v)]
    except ValueError as e:
        raise GrcError(f"{what}: expected real numbers: {e}") from e
    return out
