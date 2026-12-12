import sys

import numpy as np
from gnuradio import gr

from .cw import CwReceiver
from .psk import PskReceiver
from .rtty import RttyReceiver


class rtty_text_sink(gr.sync_block):
    """RTTY text on the radio's screen; in GNU Radio on a PC, printed to the console."""

    def __init__(self, samp_rate=6000.0, baud=45.45, quality=0.75, usos=True):
        gr.sync_block.__init__(self, name="RTTY Text Display", in_sig=[np.float32], out_sig=None)
        self.rx = RttyReceiver(samp_rate, baud, quality, usos)

    def work(self, input_items, output_items):
        t = self.rx.feed(input_items[0])
        if t:
            sys.stdout.write(t)
            sys.stdout.flush()
        return len(input_items[0])


class cw_text_sink(gr.sync_block):
    """Morse text on the radio's screen; in GNU Radio on a PC, printed to the console."""

    def __init__(self, samp_rate=500.0, quality=0.75, min_wpm=5.0, max_wpm=45.0):
        gr.sync_block.__init__(self, name="CW Text Display", in_sig=[np.float32], out_sig=None)
        self.rx = CwReceiver(samp_rate, quality, min_wpm, max_wpm)

    def work(self, input_items, output_items):
        t = self.rx.feed(input_items[0])
        if t:
            sys.stdout.write(t)
            sys.stdout.flush()
        return len(input_items[0])


class psk_text_sink(gr.sync_block):
    """PSK31 text on the radio's screen; in GNU Radio on a PC, printed to the console."""

    def __init__(self, samp_rate=500.0, baud=31.25, quality=0.5):
        gr.sync_block.__init__(self, name="PSK Text Display", in_sig=[np.float32, np.float32], out_sig=None)
        self.rx = PskReceiver(samp_rate, baud, quality)

    def work(self, input_items, output_items):
        t = self.rx.feed(input_items[0], input_items[1])
        if t:
            sys.stdout.write(t)
            sys.stdout.flush()
        return len(input_items[0])
