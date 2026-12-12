"""Run under GNU Radio's python: probe responses of blocks whose internals we mirror."""
import json
from gnuradio import gr, blocks, filter as grfilter, analog
def run(blk, data):
    tb = gr.top_block(); src = blocks.vector_source_f(data); snk = blocks.vector_sink_f()
    tb.connect(src, blk, snk); tb.run(); return list(snk.data())
def gen(blk, n):
    tb = gr.top_block(); hd = blocks.head(4, n); snk = blocks.vector_sink_f()
    tb.connect(blk, hd, snk); tb.run(); return list(snk.data())
imp = [1.0] + [0.0] * 39
step = [1.0] * 40
ramp = [0.1 * i for i in range(40)]
out = {
  "dc_short_4_imp": run(grfilter.dc_blocker_ff(4, False), imp),
  "dc_long_4_imp": run(grfilter.dc_blocker_ff(4, True), imp),
  "dc_long_4_step": run(grfilter.dc_blocker_ff(4, True), step),
  "ma_4_ramp": run(blocks.moving_average_ff(4, 0.5, 4000, 1), ramp),
  "sp_iir": run(grfilter.single_pole_iir_filter_ff(0.25, 1), imp),
  "agc": run(analog.agc_ff(0.1, 1.0, 1.0, 4.0), [0.5, -0.5] * 20),
  "agc_nomax": run(analog.agc_ff(0.1, 1.0, 1.0, 0.0), [0.1] * 40),
  "thr": run(blocks.threshold_ff(0.2, 0.8, 0), [0, 0.5, 0.9, 0.5, 0.1, 0.5, 1.0, 0.3] * 5),
  "cos": gen(analog.sig_source_f(48000, analog.GR_COS_WAVE, 1000, 2.0, 0.5, 0.0), 40),
  "sin_phase": gen(analog.sig_source_f(48000, analog.GR_SIN_WAVE, 1000, 1.0, 0.0, 0.3), 40),
  "sqr": gen(analog.sig_source_f(8, analog.GR_SQR_WAVE, 1, 1.0, 0.0, 0.0), 24),
  "tri": gen(analog.sig_source_f(8, analog.GR_TRI_WAVE, 1, 1.0, 0.0, 0.0), 24),
  "saw": gen(analog.sig_source_f(8, analog.GR_SAW_WAVE, 1, 1.0, 0.0, 0.0), 24),
  "const": gen(analog.sig_source_f(8, analog.GR_CONST_WAVE, 1, 0.7, 0.1, 0.0), 4),
  "delay3": run(blocks.delay(4, 3), ramp),
  "deemph": run(analog.fm_deemph(48000, 75e-6), imp),
}
print(json.dumps(out))
