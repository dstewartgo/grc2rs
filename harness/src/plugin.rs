//! Runs plugin files on the PC as the radio would: one program for every flowgraph.
//!
//!   grc2rs-harness-plugin <flowgraph.fgp> <input.f32> <output> [most cycles a frame] [large]
//!   grc2rs-harness-plugin <flowgraph.fgp> --fuzz <rounds> [large]
//!
//! The output: its text, or its samples (f32) when it ends in those. A refused file: the reason, exit code 1.
//! `large`: more room than the radio gives (the examples that aren't for it). `--fuzz`: damaged copies, their CRC
//! made good, must be refused or run, never panic.

use grrt::plugin::{Limits, Plugin, Use};
use std::time::Instant;

/// The room on the radio (Ferrite's `fgtext` build: ferrite-flowgraph's `Plug`).
const WORDS: usize = 160;
const FLOATS: usize = 1152;

/// What the file itself asks for, so any rate and frame runs here.
fn limits(file: &[u8], cycles: u32) -> Limits {
    let frame = file.get(36..38).map_or(384, |b| u16::from_le_bytes([b[0], b[1]]));
    let rate_hz = file.get(32..36).map_or(48_000, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    Limits { rate_hz, frame, cycles, samples: true }
}

fn reader(file: &[u8]) -> impl FnMut(u32, &mut [u8]) -> bool + '_ {
    move |at, b| file.get(at as usize..at as usize + b.len()).map(|s| b.copy_from_slice(s)).is_some()
}

fn crc32(b: &[u8]) -> u32 {
    !b.iter().fold(!0u32, |c, &x| (0..8).fold(c ^ x as u32, |c, _| if c & 1 != 0 { c >> 1 ^ 0xEDB8_8320 } else { c >> 1 }))
}

fn fuzz<const W: usize, const F: usize>(file: &[u8], rounds: u32, cycles: u32) {
    let mut p: Box<Plugin<W, F>> = Box::default();
    assert!(p.load(&limits(file, cycles), &mut reader(file)).is_ok(), "the undamaged file");
    let (mut ran, mut refused, mut s) = (0u32, 0u32, 0x9E37_79B9_7F4A_7C15u64);
    let mut rnd = |n: u32| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 32) as u32) % n.max(1)
    };
    let good = limits(file, cycles);
    // the header's counts and the program mostly, sometimes the coefficients
    let prog = 8 + 4 * u16::from_le_bytes([file[40], file[41]]) as u32;
    let all = file.len() as u32 - 36;
    for _ in 0..rounds {
        let mut f = file.to_vec();
        for _ in 0..1 + rnd(3) {
            let span = if rnd(8) == 0 { all } else { prog };
            let at = (36 + rnd(span)) as usize;
            if rnd(2) == 0 {
                f[at] = match rnd(4) {
                    0 => rnd(256) as u8,
                    1 => rnd(20) as u8,
                    2 => f[at] ^ 1 << rnd(8),
                    _ => f[at].wrapping_add(rnd(3) as u8).wrapping_sub(1),
                };
            } else {
                // odd sizes, and as f32: NaN, infinity, the largest
                let v = [0, 1, 2, 5, 384, 4_096, 0xFFFF, 0x1_0000, u32::MAX, 0x7FC0_0000, 0x7F80_0000, 0x7F7F_FFFF];
                let at = at & !3;
                f[at..at + 4].copy_from_slice(&v[rnd(12) as usize].to_le_bytes());
            }
        }
        let c = crc32(&f[16..]);
        f[12..16].copy_from_slice(&c.to_le_bytes());
        if p.load(&good, &mut reader(&f)).is_ok() {
            ran += 1;
            for _ in 0..40 {
                let x: Vec<f32> = (0..good.frame).map(|_| rnd(2_001) as f32 / 1_000.0 - 1.0).collect();
                p.run(&x, &mut |_| {}, &mut |_| {});
            }
        } else {
            assert!(!p.loaded() && p.name().is_empty());
            refused += 1;
        }
    }
    for n in 0..file.len() {
        assert!(p.load(&good, &mut reader(&file[..n])).is_err(), "cut short at {n}");
    }
    println!("{{\"ran\": {ran}, \"refused\": {refused}}}");
}

struct Run {
    out: Vec<u8>,
    frames: u32,
    ns: f64,
    name: String,
    used: Use,
}

fn run<const W: usize, const F: usize>(file: &[u8], lim: &Limits, x: &[f32]) -> Run {
    let mut p: Box<Plugin<W, F>> = Box::default();
    if let Err(e) = p.load(lim, &mut reader(file)) {
        println!("{{\"error\": \"{e:?}\"}}");
        std::process::exit(1);
    }
    let (mut out, mut samples, mut frames) = (Vec::new(), Vec::<f32>::new(), 0);
    let t0 = Instant::now();
    for f in x.chunks_exact(lim.frame as usize) {
        p.run(f, &mut |c| out.push(c), &mut |y| samples.extend_from_slice(y));
        frames += 1;
    }
    let ns = t0.elapsed().as_nanos() as f64 / frames.max(1) as f64;
    out.extend(samples.iter().flat_map(|v| v.to_le_bytes()));
    Run { out, frames, ns, name: String::from_utf8_lossy(p.name()).into_owned(), used: p.used() }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let file = std::fs::read(&args[1]).expect("plugin file");
    if args[2] == "--fuzz" {
        let rounds = args[3].parse().expect("rounds");
        if args.len() > 4 {
            fuzz::<4_096, 32_768>(&file, rounds, 20_000_000);
        } else {
            fuzz::<WORDS, FLOATS>(&file, rounds, 480_000);
        }
        return;
    }
    let raw = std::fs::read(&args[2]).expect("input file");
    let x: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let lim = limits(&file, args.get(4).map_or(u32::MAX, |c| c.parse().expect("cycles")));
    let r = if args.len() > 5 { run::<4_096, 32_768>(&file, &lim, &x) } else { run::<WORDS, FLOATS>(&file, &lim, &x) };
    std::fs::write(&args[3], &r.out).expect("output file");
    println!(
        "{{\"frames\": {}, \"ns_per_frame\": {:.1}, \"name\": \"{}\", \"words\": {}, \"floats\": {}, \"cycles\": {}, \"room_words\": {WORDS}, \"room_floats\": {FLOATS}}}",
        r.frames, r.ns, r.name, r.used.words, r.used.floats, r.used.cycles
    );
}
