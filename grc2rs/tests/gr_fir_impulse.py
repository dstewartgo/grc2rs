"""Run under GNU Radio's python: impulse responses of FIR-family blocks (alignment check)."""
import json
from gnuradio import gr, blocks, filter as grfilter
taps = [float(k + 1) for k in range(7)]  # 1..7, easy to spot
def run(blk, n=40):
    tb = gr.top_block(); src = blocks.vector_source_f([0.0, 1.0] + [0.0] * (n - 2)); snk = blocks.vector_sink_f()
    tb.connect(src, blk, snk); tb.run(); return list(snk.data())
out = {
  "fir": run(grfilter.fir_filter_fff(1, taps)),
  "fir_dec2": run(grfilter.fir_filter_fff(2, taps)),
  "fir_dec3": run(grfilter.fir_filter_fff(3, taps)),
  "interp2": run(grfilter.interp_fir_filter_fff(2, taps)),
  "interp3": run(grfilter.interp_fir_filter_fff(3, taps)),
  "rs_custom_3_2": run(grfilter.rational_resampler_fff(3, 2, taps, 0.0)),
  "iir": run(grfilter.iir_filter_ffd([1.0, 0.5], [1.0, 0.25], True)),
}
print(json.dumps(out))
