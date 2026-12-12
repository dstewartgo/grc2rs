"""GNU Radio blocks for flowgraphs that grc2rs compiles for the radio."""

from .cw import CwReceiver  # noqa: F401
from .psk import PskReceiver  # noqa: F401
from .rtty import RttyReceiver  # noqa: F401

try:
    from .blocks import cw_text_sink, psk_text_sink, rtty_text_sink  # noqa: F401
except ImportError:  # no GNU Radio in this Python: the plain receiver only
    pass
