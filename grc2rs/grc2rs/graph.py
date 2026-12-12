"""Turn a loaded .grc into a static, fixed-frame execution plan.

The radio's ADC delivers audio in fixed DMA frames (Ferrite: 384 samples at
48 kHz = 8 ms). Every block in the plan runs once per frame on a whole number
of samples, so all buffers can be statically sized and the cost per frame is
constant: no scheduler, no heap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction

from .blocks import (IGNORED_IDS, IGNORED_PREFIXES, PASSTHROUGH_IDS, Node, align_delay, build_node)
from .grc import VARIABLE_BLOCK_IDS, GrcError, RawGraph


@dataclass
class Plan:
    title: str
    order: list[Node]  # topological; excludes source/sink/null
    nodes: dict[str, Node]
    inputs: dict[str, list[str]]  # node -> producer per input port
    rate: dict[str, Fraction]  # node -> output sample rate (Hz)
    count: dict[str, int]  # node -> output samples per frame
    lead: dict[str, int | None]  # node -> output delay vs GNU Radio (None: not a pure delay)
    source: Node
    sink: Node
    in_rate: Fraction
    out_rate: Fraction
    frame_in: int
    frame_out: int
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def sink_input(self) -> str:
        return self.inputs[self.sink.name][0]

    @property
    def sink_lead(self) -> int | None:
        return self.lead[self.sink_input]

    def frame_ms(self) -> float:
        return float(self.frame_in / self.in_rate) * 1000.0

    def slots(self) -> tuple[list[int], dict[str, int]]:
        """Frame buffers shared between blocks: a buffer is free again once the last block reading it has run.
        Returns (samples in each buffer, which buffer each block writes)."""
        last: dict[str, int] = {}
        for i, n in enumerate(self.order):
            for s in self.inputs[n.name]:
                last[s] = i
        for s in self.inputs[self.sink.name]:
            last[s] = len(self.order)
        sizes: list[int] = []
        free: list[int] = []
        of: dict[str, int] = {}
        for i, n in enumerate(self.order):
            want = self.count[n.name]
            fit = [k for k in free if sizes[k] >= want]
            if fit:
                k = min(fit, key=lambda j: sizes[j])
            elif free:
                k = max(free, key=lambda j: sizes[j])  # the largest free one, grown
                sizes[k] = want
            else:
                k = len(sizes)
                sizes.append(want)
            if k in free:
                free.remove(k)
            of[n.name] = k
            for s in set(self.inputs[n.name]):
                if last.get(s) == i and s in of:
                    free.append(of[s])
            if n.name not in last:
                free.append(k)
        return sizes, of

    def budget(self) -> dict[str, float]:
        """Rough per-second cost and static RAM, for a go/no-go on the MCU."""
        ops = sum(n.ops_per_out * float(self.rate[n.name]) for n in self.order)
        buf_bytes = 4 * sum(self.slots()[0])
        state = sum(n.state_bytes for n in self.order)
        if self.sink.text:
            ops += self.sink.ops_per_out * float(self.rate[self.sink.name])
            state += self.sink.state_bytes
        return {"mac_per_s": ops, "buffer_bytes": buf_bytes, "state_bytes": state}


def _rewire(g: RawGraph, warnings: list[str], notes: list[str]) -> tuple[list[str], list[tuple[str, int, str, int]]]:
    """Drop disabled/variable/ignored blocks, resolve bypassed + passthrough +
    virtual blocks into direct connections. Returns (active block names, conns)."""
    blocks = g.blocks
    alive = {n for n, b in blocks.items() if b.state != "disabled" and b.grc_id not in VARIABLE_BLOCK_IDS}
    conns = [c for c in g.connections if c[0] in alive and c[2] in alive]

    # Virtual sinks/sources: virtual_source(stream_id) reads what feeds virtual_sink(stream_id).
    vsink_feed: dict[str, tuple[str, int]] = {}
    for s, sp, d, dp in conns:
        if blocks[d].grc_id == "virtual_sink":
            vsink_feed[str(blocks[d].params.get("stream_id"))] = (s, sp)
    resolved = []
    for s, sp, d, dp in conns:
        if blocks[d].grc_id == "virtual_sink":
            continue
        if blocks[s].grc_id == "virtual_source":
            sid = str(blocks[s].params.get("stream_id"))
            if sid not in vsink_feed:
                raise GrcError(f"{s}: no virtual_sink with stream_id {sid!r}")
            s, sp = vsink_feed[sid]
        resolved.append((s, sp, d, dp))
    conns = resolved
    alive = {n for n in alive if blocks[n].grc_id not in ("virtual_sink", "virtual_source")}

    # Bypassed blocks (GRC "bypass" state) and rate limiters become wires.
    def is_wire(n: str) -> bool:
        return blocks[n].state == "bypassed" or blocks[n].grc_id in PASSTHROUGH_IDS

    for n in sorted(x for x in alive if is_wire(x)):
        ins = [(s, sp) for s, sp, d, dp in conns if d == n]
        if len(ins) != 1:
            raise GrcError(f"{n}: a bypassed/passthrough block needs exactly one input")
        s0, sp0 = ins[0]
        conns = [(s0, sp0, d, dp) if s == n else (s, sp, d, dp) for s, sp, d, dp in conns if d != n]
        alive.discard(n)
        what = "throttle (the ADC paces the radio)" if blocks[n].grc_id in PASSTHROUGH_IDS else "bypassed block"
        notes.append(f"{n}: {what} treated as a wire")

    for n in sorted(alive):
        gid = blocks[n].grc_id
        if gid in IGNORED_IDS or gid.startswith(IGNORED_PREFIXES):
            alive.discard(n)
            conns = [c for c in conns if c[0] != n and c[2] != n]
            notes.append(f"{n}: {gid} is a desktop display and is not compiled")
    return sorted(alive), conns


def plan(g: RawGraph, frame_in: int | None = None, in_rate: float | None = None) -> Plan:
    notes: list[str] = []
    warnings: list[str] = []
    active, conns = _rewire(g, warnings, notes)

    unsupported = []
    nodes: dict[str, Node] = {}
    for n in active:
        try:
            nodes[n] = build_node(g, g.blocks[n])
        except GrcError as e:
            unsupported.append(str(e))
    if unsupported:
        raise GrcError("this flowgraph uses blocks or settings the compiler does not support yet:\n  - "
                       + "\n  - ".join(unsupported))

    sources = [n for n in nodes.values() if n.role == "source"]
    sinks = [n for n in nodes.values() if n.role == "sink"]
    if len(sources) != 1:
        raise GrcError(f"need exactly one radio audio source (audio_source or a float blocks_file_source); "
                       f"found {len(sources)}")
    if len(sinks) != 1:
        raise GrcError(f"need exactly one radio sink (audio_sink or a float blocks_file_sink for the speaker, "
                       f"grrt_rtty_text_sink, grrt_cw_text_sink or grrt_psk_text_sink for the screen); "
                       f"found {len(sinks)}")
    source, sink = sources[0], sinks[0]

    # Wire up inputs.
    inputs: dict[str, list[str | None]] = {n.name: [None] * n.n_in for n in nodes.values()}
    for s, sp, d, dp in conns:
        if s not in nodes or d not in nodes:
            continue
        if sp >= nodes[s].n_out:
            raise GrcError(f"{s} has no output port {sp}")
        if dp >= nodes[d].n_in:
            raise GrcError(f"{d} has no input port {dp}")
        if inputs[d][dp] is not None:
            raise GrcError(f"{d} input {dp} is connected more than once")
        inputs[d][dp] = s

    # Keep only what feeds the speaker.
    needed: set[str] = set()
    stack = [sink.name]
    while stack:
        n = stack.pop()
        if n in needed:
            continue
        needed.add(n)
        for p, src in enumerate(inputs[n]):
            if src is None:
                raise GrcError(f"{n} input {p} is not connected")
            stack.append(src)
    if source.name not in needed:
        raise GrcError("the speaker sink is not fed by the radio source")
    for n in sorted(set(nodes) - needed):
        if nodes[n].role != "null":
            notes.append(f"{n}: does not feed the speaker, not compiled")
    nodes = {k: v for k, v in nodes.items() if k in needed}
    inputs_ok: dict[str, list[str]] = {k: [s for s in v] for k, v in inputs.items() if k in needed}  # type: ignore

    # Topological order (Kahn), stable by name.
    indeg = {n: len(set(inputs_ok[n])) for n in nodes}
    users: dict[str, set[str]] = {n: set() for n in nodes}
    for n, srcs in inputs_ok.items():
        for s in set(srcs):
            users[s].add(n)
    ready = sorted(n for n, d in indeg.items() if d == 0)
    topo: list[str] = []
    while ready:
        n = ready.pop(0)
        topo.append(n)
        for u in sorted(users[n]):
            indeg[u] -= 1
            if indeg[u] == 0:
                ready.append(u)
        ready.sort()
    if len(topo) != len(nodes):
        cyc = sorted(n for n in nodes if n not in topo)
        raise GrcError(f"the flowgraph has a loop through: {', '.join(cyc)}")

    # Sample rates.
    if source.rate is None:
        if in_rate is not None:
            source.rate = Fraction(in_rate).limit_denominator(1_000_000)
        elif "samp_rate" in g.variables:
            source.rate = Fraction(g.variables["samp_rate"]).limit_denominator(1_000_000)
            notes.append(f"{source.name}: input rate taken from variable samp_rate = {float(source.rate):g} Hz")
        else:
            raise GrcError("cannot tell the input sample rate: pass --in-rate or define a samp_rate variable")
    elif in_rate is not None and Fraction(in_rate) != source.rate:
        raise GrcError(f"--in-rate {in_rate:g} disagrees with {source.name}.samp_rate = {float(source.rate):g}")

    rate: dict[str, Fraction] = {}
    lead: dict[str, int | None] = {}
    final_topo: list[str] = []
    for n in topo:
        node = nodes[n]
        if node.role in ("source", "gen"):
            rate[n] = node.rate  # type: ignore[assignment]
            lead[n] = 0
            final_topo.append(n)
            continue
        in_rates = {rate[s] for s in inputs_ok[n]}
        if len(in_rates) != 1:
            pretty = ", ".join(f"{s} @ {float(rate[s]):g} Hz" for s in inputs_ok[n])
            raise GrcError(f"{n}: inputs run at different sample rates ({pretty})")
        r_in = in_rates.pop()
        rate[n] = r_in if node.role == "sink" else r_in * node.ratio
        in_leads = {lead[s] for s in inputs_ok[n]}
        if len(in_leads) > 1 and None not in in_leads:
            # Branches reach this merge with different resampler start-up delays.
            # Delay the earlier ones so the merge pairs the same samples GNU Radio does.
            target = max(in_leads)  # type: ignore[type-var]
            for port, s in enumerate(list(inputs_ok[n])):
                gap = target - lead[s]  # type: ignore[operator]
                if gap <= 0:
                    continue
                an = f"{s}__align_{n}_{port}"
                nodes[an] = align_delay(an, gap)
                inputs_ok[an] = [s]
                inputs_ok[n][port] = an
                rate[an], lead[an] = rate[s], target
                final_topo.append(an)
            notes.append(f"{n}: inserted alignment delays so its inputs line up as in GNU Radio")
            in_leads = {target}
        final_topo.append(n)
        if len(in_leads) != 1 or None in in_leads:
            lead[n] = None
        else:
            l_in = in_leads.pop()
            scaled = l_in * (Fraction(1) if node.role == "sink" else node.ratio)
            if scaled.denominator != 1:
                warnings.append(f"{n}: upstream delay {l_in} does not map to whole output samples; "
                                f"output is not sample-identical to GNU Radio")
                lead[n] = None
            else:
                lead[n] = int(scaled) + node.lead
    out_rate = rate[sink.name]
    if sink.declared_rate is not None and Fraction(sink.declared_rate) != out_rate:
        raise GrcError(f"{sink.name} is set to {sink.declared_rate:g} Hz but the stream arriving there runs at "
                       f"{float(out_rate):g} Hz")

    topo = final_topo

    # Frame size: every buffer must hold a whole number of samples per frame.
    in_r = source.rate
    rel = [rate[n] / in_r for n in topo]
    unit = 1
    for r in rel:
        unit = unit * r.denominator // math.gcd(unit, r.denominator)
    if frame_in is None:
        frame_in = unit * max(1, -(-int(in_r * Fraction(8, 1000)) // unit))  # ~8 ms
    if frame_in % unit:
        ok = [unit * k for k in range(1, 6)]
        raise GrcError(f"frame of {frame_in} input samples does not divide evenly through the rate changes; "
                       f"use a multiple of {unit} (e.g. {', '.join(map(str, ok))})")
    count = {n: int(frame_in * rate[n] / in_r) for n in topo}

    order = [nodes[n] for n in topo if nodes[n].role in ("proc", "gen")]
    for node in order:
        if "{CAP}" in node.rust_type:
            cap = node.lead + count[node.name] + int(node.ratio.numerator) + 2
            node.rust_type = node.rust_type.replace("{CAP}", str(cap))
            node.rust_new = node.rust_new.replace("{CAP}", str(cap))
            node.state_bytes += 4 * cap

    p = Plan(title=g.title, order=order, nodes=nodes, inputs=inputs_ok, rate=rate, count=count, lead=lead,
             source=source, sink=sink, in_rate=in_r, out_rate=out_rate, frame_in=frame_in,
             frame_out=count[sink.name], notes=notes, warnings=warnings)
    if any(n.uses_f64 for n in order):
        p.notes.append("uses double-precision IIR maths (software-emulated on Cortex-M4F; fine for low orders)")
    return p
