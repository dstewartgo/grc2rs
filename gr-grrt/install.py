#!/usr/bin/env python3
"""Installs the grrt blocks into the GNU Radio of the Python that runs this (e.g. ~/radioconda/python.exe):

    python install.py            then look under [Handheld Radio] in GNU Radio Companion
    python install.py --remove
"""

import shutil
import sys
import sysconfig
from pathlib import Path

from gnuradio import gr

HERE = Path(__file__).resolve().parent
pkg = Path(sysconfig.get_paths()["purelib"]) / "grrt"
blocks = Path(gr.prefix()) / "share" / "gnuradio" / "grc" / "blocks"
shutil.rmtree(pkg, ignore_errors=True)
for y in sorted((HERE / "grc").glob("*.block.yml")):
    (blocks / y.name).unlink(missing_ok=True)
    if "--remove" not in sys.argv[1:]:
        shutil.copyfile(y, blocks / y.name)
if "--remove" not in sys.argv[1:]:
    shutil.copytree(HERE / "python" / "grrt", pkg, ignore=shutil.ignore_patterns("__pycache__"))
print("removed" if "--remove" in sys.argv[1:] else "installed", pkg)
