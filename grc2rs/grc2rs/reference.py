"""Reference implementations used to check the generated firmware code.

* `simulate_numpy` runs the compiled Plan with each block's numpy/scipy model.
  It is independent of the Rust code and needs no GNU Radio install.
* `run_gnuradio` runs the original .grc in real GNU Radio (e.g. radioconda),
  with its radio source/sink swapped for float files and display blocks
  removed. This is the ground truth.
"""

from __future__ import annotations

import copy
import os
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import yaml

from .graph import Plan


def simulate_numpy(plan: Plan, x: np.ndarray) -> np.ndarray:
    outs: dict[str, np.ndarray] = {plan.source.name: x.astype(np.float64)}
    for node in plan.order:
        if node.role == "gen":
            n = int(len(x) * Fraction(plan.rate[node.name]) / plan.in_rate)
            outs[node.name] = node.ref(n)
        else:
            outs[node.name] = np.asarray(node.ref([outs[s] for s in plan.inputs[node.name]]), dtype=np.float64)
    return outs[plan.sink_input].astype(np.float32)


# ---------------------------------------------------------------------------
# Real GNU Radio
# ---------------------------------------------------------------------------

def find_gnuradio_python() -> Path | None:
    cands = []
    if os.environ.get("GRC2RS_GR_PYTHON"):
        cands.append(Path(os.environ["GRC2RS_GR_PYTHON"]))
    home = Path.home()
    cands += [home / "radioconda" / "python.exe", home / "radioconda" / "bin" / "python",
              Path("/usr/bin/python3")]
    for c in cands:
        if c.exists():
            r = subprocess.run([str(c), "-c", "import gnuradio.gr"], capture_output=True)
            if r.returncode == 0:
                return c
    return None


def _grcc_for(py: Path) -> list[str]:
    for c in (py.parent / "Scripts" / "grcc.exe", py.parent / "grcc", py.parent / "Library" / "bin" / "grcc.exe"):
        if c.exists():
            return [str(c)]
    found = shutil.which("grcc")
    if found:
        return [found]
    raise RuntimeError(f"found GNU Radio python at {py} but no grcc next to it")


_GUI_VARIABLES = {"qtgui_range", "qtgui_entry", "qtgui_check_box", "qtgui_push_button", "qtgui_chooser"}


def prepare_grc_for_reference(grc: Path, in_file: Path, out_file: Path, dest: Path) -> Path:
    """Write a copy of the .grc that reads/writes float files and runs headless."""
    doc = yaml.safe_load(grc.read_text(encoding="utf-8"))
    doc = copy.deepcopy(doc)
    opts = doc.setdefault("options", {}).setdefault("parameters", {})
    opts["generate_options"] = "no_gui"
    opts["run_options"] = "run"
    opts["id"] = "grc2rs_reference"
    opts["output_language"] = "python"
    for b in doc.get("blocks") or []:
        st = b.setdefault("states", {})
        if st.get("state", "enabled") == "disabled":
            continue
        p = b.setdefault("parameters", {})
        bid = b["id"]
        if bid == "audio_source":
            b["id"] = "blocks_file_source"
            b["parameters"] = {"file": str(in_file), "type": "float", "repeat": "False", "vlen": "1",
                               "offset": "0", "length": "0", "begin_tag": "pmt.PMT_NIL",
                               "comment": "", "affinity": "", "alias": "", "maxoutbuf": "0", "minoutbuf": "0"}
        elif bid == "blocks_file_source":
            p["file"] = str(in_file)
            p["repeat"] = "False"
        elif bid == "audio_sink":
            b["id"] = "blocks_file_sink"
            b["parameters"] = {"file": str(out_file), "type": "float", "unbuffered": "False",
                               "append": "False", "vlen": "1", "comment": "", "affinity": "", "alias": ""}
        elif bid in ("grrt_rtty_text_sink", "grrt_cw_text_sink", "grrt_psk_text_sink"):  # tapped: the soft bits arriving at it (its text is compared apart)
            b["id"] = "blocks_file_sink"
            b["parameters"] = {"file": str(out_file), "type": "float", "unbuffered": "False",
                               "append": "False", "vlen": "1", "comment": "", "affinity": "", "alias": ""}
        elif bid == "blocks_file_sink":
            p["file"] = str(out_file)
            p["append"] = "False"
        elif bid in _GUI_VARIABLES:
            b["id"] = "variable"
            b["parameters"] = {"value": p.get("value", "0"), "comment": ""}
        elif bid.startswith("qtgui_"):
            st["state"] = "disabled"
        elif bid in ("blocks_throttle", "blocks_throttle2"):
            st["state"] = "bypassed"
    # a sink's second input (PSK's Q) goes nowhere: the file takes one
    sinks = {b["name"] for b in doc.get("blocks") or [] if b["id"] == "blocks_file_sink"}
    for k, c in enumerate(doc.get("connections") or []):
        if c[2] in sinks and int(c[3]) > 0:
            null = f"grc2rs_null_{k}"
            doc["blocks"].append({"name": null, "id": "blocks_null_sink", "states": {"state": "enabled", "coordinate": [8, 8], "rotation": 0},
                                  "parameters": {"type": "float", "vlen": "1", "num_inputs": "1", "bus_structure_sink": "[[0,],]",
                                                 "comment": "", "affinity": "", "alias": ""}})
            c[2], c[3] = null, "0"
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / "reference.grc"
    out.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return out


def run_gnuradio(grc: Path, in_file: Path, out_file: Path, workdir: Path, py: Path) -> np.ndarray:
    ref_grc = prepare_grc_for_reference(grc, in_file, out_file, workdir)
    if out_file.exists():
        out_file.unlink()
    env = dict(os.environ)
    r = subprocess.run(_grcc_for(py) + ["-o", str(workdir), str(ref_grc)], capture_output=True, text=True, env=env)
    script = workdir / "grc2rs_reference.py"
    if r.returncode != 0 or not script.exists():
        raise RuntimeError(f"grcc failed:\n{r.stdout}\n{r.stderr}")
    r = subprocess.run([str(py), str(script)], capture_output=True, text=True, env=env, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"GNU Radio run failed:\n{r.stdout}\n{r.stderr}")
    return np.fromfile(out_file, dtype="<f4")


if __name__ == "__main__":  # pragma: no cover
    print(find_gnuradio_python() or "no GNU Radio found", file=sys.stderr)
