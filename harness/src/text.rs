//! Usage: grc2rs-harness-text <input.f32> <output.txt>
//!
//! As `grc2rs-harness`, for a flowgraph that ends in text: its characters go to the output file.

use std::time::Instant;

#[allow(dead_code)]
mod flowgraph {
    // Written by `grc2rs test` before each build.
    include!("generated_text.rs");
}

use flowgraph::{Flowgraph, FRAME_IN};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let raw = std::fs::read(&args[1]).expect("input file");
    let samples: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let mut fg: Box<Flowgraph> = Box::new(Flowgraph::new());
    let mut text = Vec::new();
    let mut frames = 0;
    let t0 = Instant::now();
    for f in samples.chunks_exact(FRAME_IN) {
        fg.process(f.try_into().unwrap(), &mut |c| text.push(c));
        frames += 1;
    }
    let ns = t0.elapsed().as_nanos() as f64 / (frames.max(1)) as f64;
    std::fs::write(&args[2], &text).expect("output file");
    println!("{{\"frames\": {frames}, \"in_samples\": {}, \"ns_per_frame\": {ns:.1}, \"state_bytes\": {}}}",
        frames * FRAME_IN, std::mem::size_of::<Flowgraph>());
}
