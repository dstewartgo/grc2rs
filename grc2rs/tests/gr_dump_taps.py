"""Run under GNU Radio's python: dumps reference taps as JSON for test_firdes.py."""
import json
from gnuradio.filter import firdes
from gnuradio.fft import window
from gnuradio import filter as grfilter

cases = {
  "lp_hamming": firdes.low_pass(1, 48000, 3000, 500),
  "lp_kaiser": firdes.low_pass(2.5, 48000, 4000, 1000, window.WIN_KAISER, 7.0),
  "lp_blackman": firdes.low_pass(1, 24000, 1200, 300, window.WIN_BLACKMAN),
  "hp_hann": firdes.high_pass(1, 48000, 300, 100, window.WIN_HANN),
  "bp_hamming": firdes.band_pass(1, 48000, 1000, 2500, 400),
  "br_bh": firdes.band_reject(1, 48000, 1000, 2500, 800, window.WIN_BLACKMAN_hARRIS),
  "win_kaiser": window.build(window.WIN_KAISER, 31, 5.0),
}
# default resampler design (taps chosen internally) - recover by impulse response
from gnuradio import gr, blocks
for (i, d) in [(1, 2), (3, 2), (2, 3), (5, 4)]:
    tb = gr.top_block()
    src = blocks.vector_source_f([1.0] + [0.0] * 4000)
    rs = grfilter.rational_resampler_fff(i, d, [], 0.0)
    snk = blocks.vector_sink_f()
    tb.connect(src, rs, snk); tb.run()
    cases[f"rs_{i}_{d}_impulse"] = list(snk.data())
print(json.dumps({k: list(v) for k, v in cases.items()}))
