//! Usage: grc2rs-harness <input.f32> <output.f32>
//!
//! Streams raw little-endian f32 samples (the format of GNU Radio's float
//! file source/sink) through the generated flowgraph in fixed frames, exactly
//! as the radio's DSP task would, and prints one JSON line of statistics.
//! A trailing partial frame is dropped, as on the radio.

use std::time::Instant;

#[allow(dead_code)]
mod flowgraph {
    // Written by `grc2rs` before each build.
    include!("generated.rs");
}

use flowgraph::{Flowgraph, FRAME_IN, FRAME_OUT};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: {} <input.f32> <output.f32>", args[0]);
        std::process::exit(2);
    }
    let raw = std::fs::read(&args[1]).unwrap_or_else(|e| {
        eprintln!("cannot read {}: {e}", args[1]);
        std::process::exit(1);
    });
    let samples: Vec<f32> = raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();

    // Box: the struct can be large, keep it off the (small, on Windows) main stack.
    let mut fg: Box<Flowgraph> = Box::new(Flowgraph::new());
    let frames = samples.len() / FRAME_IN;
    let mut out = Vec::with_capacity(frames * FRAME_OUT * 4);
    let mut inp = [0.0f32; FRAME_IN];
    let mut frame_out = [0.0f32; FRAME_OUT];

    let t0 = Instant::now();
    for f in 0..frames {
        inp.copy_from_slice(&samples[f * FRAME_IN..(f + 1) * FRAME_IN]);
        fg.process(&inp, &mut frame_out);
        for v in frame_out.iter() {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    let elapsed = t0.elapsed();

    std::fs::write(&args[2], &out).unwrap_or_else(|e| {
        eprintln!("cannot write {}: {e}", args[2]);
        std::process::exit(1);
    });
    let ns_per_frame = if frames > 0 { elapsed.as_nanos() as f64 / frames as f64 } else { 0.0 };
    println!(
        "{{\"frames\": {frames}, \"frame_in\": {FRAME_IN}, \"frame_out\": {FRAME_OUT}, \
         \"in_samples\": {}, \"out_samples\": {}, \"ns_per_frame\": {ns_per_frame:.1}, \
         \"gr_lead\": {}}}",
        frames * FRAME_IN,
        frames * FRAME_OUT,
        match flowgraph::GR_LEAD {
            Some(v) => v.to_string(),
            None => "null".to_string(),
        }
    );
}
