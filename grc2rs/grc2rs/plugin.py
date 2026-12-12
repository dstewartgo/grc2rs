"""Write a Plan as a plugin: the flowgraph as data, run by the firmware's own blocks. The file's format is described
in runtime/src/plugin.rs, which reads it."""

from __future__ import annotations

import re
import struct
import zlib

from .blocks import F32, F64, Count, Node, Taps
from .grc import GrcError
from .graph import Plan

FORMAT = 1
NAME = 16  # the file's room for one
SHOWN = 10  # what the radio's screen has room for
INPUT = 0xFF
BUFS, BLOCKS, MAX_IN = 16, 64, 4
OPS = {"ADD": 1, "SUB": 2, "MULTIPLY": 3, "DIVIDE": 4, "ABS": 5, "MULTIPLY_CONST": 6, "ADD_CONST": 7, "THRESHOLD": 8,
       "DELAY": 9, "FIR": 10, "INTERP_FIR": 11, "RESAMPLER": 12, "IIR": 13, "SINGLE_POLE": 14, "MOVING_AVERAGE": 15,
       "DC_BLOCKER": 16, "AGC": 17, "SIG_SOURCE": 18, "SAMPLES": 64, "RTTY_TEXT": 65, "CW_TEXT": 66, "PSK_TEXT": 67}


def _f32(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


def _word(*b: int) -> int:
    return int.from_bytes(bytes(b), "little")


def screen_name(title: str) -> str:
    """The name on the radio: the flowgraph's title, without "text" at its end (they all give text)."""
    s = re.sub(r"\s+text$", "", title.strip(), flags=re.I)
    if not s or len(s) > SHOWN or not s.isascii() or not s.isprintable():
        raise GrcError(f"{title!r} can't be the name on the radio, which takes 1 to {SHOWN} plain characters: "
                       f"give one with --name")
    return s


def build(plan: Plan, name: str | None = None, tap: bool = False) -> bytes:
    """The file. `tap`: end in the samples arriving at the sink instead (for the tests)."""
    if not plan.sink.text and not tap:
        raise GrcError("a plugin must end in text (RTTY, CW or PSK Text Display), not in the speaker")
    if plan.in_rate.denominator != 1:
        raise GrcError("a plugin's input rate must be a whole number of Hz")
    sizes, slot_of = plan.slots()
    if len(sizes) > BUFS or len(plan.order) + 1 > BLOCKS:
        raise GrcError(f"too large for a plugin: {len(plan.order)} blocks and {len(sizes)} buffers, "
                       f"at most {BLOCKS - 1} and {BUFS}")
    prog: list[int] = list(sizes)
    coefs: list[int] = []
    places: dict[tuple[int, ...], int] = {}

    def settings(node: Node, op: tuple) -> list[int]:
        out: list[int] = []
        for p in op[1:]:
            if isinstance(p, F32):
                out.append(_f32(p.v))
            elif isinstance(p, F64):
                out += struct.unpack("<II", struct.pack("<d", p.v))
            elif isinstance(p, Taps):
                key = tuple(_f32(v) for v in p.v)
                if key not in places:  # the same filter twice (an I and Q pair) is stored once
                    places[key] = len(coefs)
                    coefs.extend(key)
                out.append(places[key])
            elif isinstance(p, Count):
                out.append(plan.count[node.name])
            else:
                out.append(int(p) & 0xFFFFFFFF)
        return out

    def add(node: Node, op: tuple, srcs: list[str], out: int) -> None:
        if len(srcs) > MAX_IN:
            raise GrcError(f"{node.name}: a block in a plugin takes at most {MAX_IN} inputs")
        s = settings(node, op)
        if len(s) > 255:
            raise GrcError(f"{node.name}: too many taps for a plugin")
        prog.append(_word(OPS[op[0]], len(srcs), out, len(s)))
        if srcs:
            ids = [INPUT if x == plan.source.name else slot_of[x] for x in srcs]
            prog.append(_word(*ids, *[0] * (4 - len(ids))))
        prog.extend(s)

    for n in plan.order:
        if n.op is None:
            raise GrcError(f"{n.name}: '{n.grc_id}' can't be in a plugin yet")
        add(n, n.op, plan.inputs[n.name], slot_of[n.name])
    if tap:
        add(plan.sink, ("SAMPLES",), [plan.sink_input], 0)
    else:
        add(plan.sink, plan.sink.op, plan.inputs[plan.sink.name], 0)
    if len(prog) > 0xFFFF or len(coefs) > 0xFFFF:
        raise GrcError("too large for a plugin")
    label = "tap" if tap else screen_name(name or plan.title)
    body = label.encode("ascii").ljust(NAME, b"\0")
    body += struct.pack("<IHBBHH", int(plan.in_rate), plan.frame_in, len(plan.order) + 1, len(sizes), len(prog), len(coefs))
    body += struct.pack(f"<{len(prog) + len(coefs)}I", *prog, *coefs)
    return b"FGPL" + struct.pack("<HHII", FORMAT, 0, len(body), zlib.crc32(body)) + body
