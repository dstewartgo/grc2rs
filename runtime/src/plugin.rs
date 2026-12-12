//! Flowgraphs as data: a file that names blocks from this library, with their settings, coefficients and
//! connections, written by `python -m grc2rs plugin` and run by [`Plugin`] without building new firmware.
//!
//! The file holds no code. [`Plugin::load`] copies it to RAM and checks all of it there, once, before anything runs:
//! the CRC, every block's type and settings, that every buffer is written before it is read and is large enough, that
//! the filters' memory fits, and an estimate of the time each frame takes. [`Plugin::process`] then makes the same
//! walk over the blocks, so a file that loaded can't index outside its memory. No `unsafe` here.
//!
//! Little-endian, whole 32-bit words:
//!
//! ```text
//! magic "FGPL" | format u16 (1) | reserved u16 (0) | bytes after these first 16, u32 | their CRC-32 (zlib's)
//! name [16], ASCII, NUL-padded | input rate, Hz u32 | input samples a frame u16 | blocks u8 | buffers u8
//! words of program u16 | coefficients u16 | the program, u32 each | the coefficients, f32 each
//! ```
//!
//! The program: each buffer's samples, a word each; then each block: op u8 | inputs u8 | output buffer u8 | settings
//! u8; a word of input buffers when it has any (four at most, 0xFF the input, unused 0); its settings, a word each.
//! The last block, and only it, is a sink. Blocks and settings: [`op`].

use crate::blocks::{dot, sin_phase};
use crate::{CwTextSink, PskCore, RttyTextSink, PSK_MEM};

pub const MAGIC: [u8; 4] = *b"FGPL";
pub const FORMAT: u16 = 1;
/// The bytes before the program.
pub const HEADER: usize = 44;
pub const NAME: usize = 16;
/// Buffers and blocks a flowgraph can have.
pub const BUFS: usize = 16;
pub const BLOCKS: usize = 64;
const INPUT: u8 = 0xFF;

/// The blocks, and their settings in order. "Coefficients": where they start among the file's.
pub mod op {
    /// No settings, one to four inputs.
    pub const ADD: u8 = 1;
    pub const SUB: u8 = 2;
    pub const MULTIPLY: u8 = 3;
    pub const DIVIDE: u8 = 4;
    /// No settings.
    pub const ABS: u8 = 5;
    /// k f32.
    pub const MULTIPLY_CONST: u8 = 6;
    pub const ADD_CONST: u8 = 7;
    /// low f32, high f32, initial f32.
    pub const THRESHOLD: u8 = 8;
    /// samples.
    pub const DELAY: u8 = 9;
    /// taps, decimation, coefficients (reversed).
    pub const FIR: u8 = 10;
    /// taps a branch, interpolation, coefficients (each branch reversed).
    pub const INTERP_FIR: u8 = 11;
    /// taps a branch, interpolation, decimation, coefficients.
    pub const RESAMPLER: u8 = 12;
    /// forward taps n, feedback taps m, then n and m f64 (two words each, low first).
    pub const IIR: u8 = 13;
    /// alpha f64.
    pub const SINGLE_POLE: u8 = 14;
    /// length, scale f32.
    pub const MOVING_AVERAGE: u8 = 15;
    /// length, long form (0, 1).
    pub const DC_BLOCKER: u8 = 16;
    /// rate f32, reference f32, gain f32, most gain f32.
    pub const AGC: u8 = 17;
    /// waveform (0 constant, 1 sine, 2 cosine, 3 square, 4 triangle, 5 saw), phase i32, step i32, amplitude f32,
    /// offset f32, samples a frame. No input.
    pub const SIG_SOURCE: u8 = 18;
    /// Sinks, from here. Samples as they are (tests on a PC; refused unless the host allows it).
    pub const SAMPLES: u8 = 64;
    /// seven places a character's bits are read (samples after its start), quality f32, unshift on space (0, 1).
    pub const RTTY_TEXT: u8 = 65;
    /// sample rate f32, quality f32, slowest wpm f32, fastest wpm f32.
    pub const CW_TEXT: u8 = 66;
    /// samples a bit, quality f32. Two inputs, I and Q.
    pub const PSK_TEXT: u8 = 67;
}

/// Each block's number of settings (the IIR's depends on its taps).
const SETTINGS: [(u8, usize); 21] = [
    (op::ADD, 0),
    (op::SUB, 0),
    (op::MULTIPLY, 0),
    (op::DIVIDE, 0),
    (op::ABS, 0),
    (op::MULTIPLY_CONST, 1),
    (op::ADD_CONST, 1),
    (op::THRESHOLD, 3),
    (op::DELAY, 1),
    (op::FIR, 3),
    (op::INTERP_FIR, 3),
    (op::RESAMPLER, 4),
    (op::SINGLE_POLE, 2),
    (op::MOVING_AVERAGE, 2),
    (op::DC_BLOCKER, 2),
    (op::AGC, 4),
    (op::SIG_SOURCE, 6),
    (op::SAMPLES, 0),
    (op::RTTY_TEXT, 9),
    (op::CW_TEXT, 4),
    (op::PSK_TEXT, 2),
];

/// Why a file was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// Not a plugin, or it couldn't be read.
    File,
    /// Another format: made by a newer (or older) grc2rs.
    Format,
    /// Damaged.
    Crc,
    /// Made for another sample rate or frame than this radio's.
    Rate,
    /// Too large for the room: its program, its coefficients, or the filters' and buffers' memory.
    Room,
    /// More work than the limit: the estimate, cycles a frame.
    Slow(u32),
    /// A block this firmware doesn't have: which block, its op.
    Unknown(u8, u8),
    /// A block's settings or connections don't hold: which block.
    Block(u8),
}

/// What the host allows.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub rate_hz: u32,
    pub frame: u16,
    /// [`Error::Slow`] above this: cycles a frame, as estimated.
    pub cycles: u32,
    /// A [`op::SAMPLES`] sink is allowed (tests).
    pub samples: bool,
}

/// What a loaded flowgraph takes of the room (program and counters; f32s), and the estimate of its time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Use {
    pub words: usize,
    pub floats: usize,
    pub cycles: u32,
}

// `None` is zero: an empty plugin is all zeros, so its room takes no flash.
#[repr(u8)]
enum Sink {
    None = 0,
    Samples,
    Rtty(RttyTextSink),
    Cw(CwTextSink),
    /// Its arrays are in `f`.
    Psk(PskCore),
}

/// A flowgraph loaded from a file, in `W` words and `F` f32s of its own.
pub struct Plugin<const W: usize, const F: usize> {
    loaded: bool,
    name: [u8; NAME],
    frame: u16,
    blocks: u8,
    nbufs: u8,
    /// Words of program in `w`; the blocks' counters follow.
    prog: u16,
    /// Coefficients in `f`; the blocks' samples follow, then the buffers.
    coefs: u16,
    /// Where the buffers start in `f`; each one's offset from there, and its size.
    bufs_at: u16,
    buf: [(u16, u16); BUFS],
    w: [u32; W],
    f: [f32; F],
    sink: Sink,
    used: Use,
}

/// A block as read from the program.
struct Block<'a> {
    op: u8,
    n_in: usize,
    out: usize,
    inp: [u8; 4],
    p: &'a [u32],
    /// Where the next block starts.
    next: usize,
}

impl Block<'_> {
    fn f(&self, i: usize) -> f32 {
        f32::from_bits(self.p[i])
    }
    fn n(&self, i: usize) -> usize {
        self.p[i] as usize
    }
}

fn block(w: &[u32], at: usize) -> Option<Block<'_>> {
    let [op, n_in, out, np] = w.get(at)?.to_le_bytes();
    let more = (n_in != 0) as usize;
    let inp = if more != 0 { w.get(at + 1)?.to_le_bytes() } else { [0; 4] };
    let p = at + 1 + more;
    let next = p + np as usize;
    Some(Block { op, n_in: n_in as usize, out: out as usize, inp, p: w.get(p..next)?, next })
}

/// An f64 in two words, low first.
fn f64_at(p: &[u32], i: usize) -> f64 {
    f64::from_bits(p[i] as u64 | (p[i + 1] as u64) << 32)
}

/// What a block gives and takes, by its settings.
struct Need {
    /// Output samples a frame.
    out: usize,
    words: usize,
    floats: usize,
    cycles: u32,
}

// The estimate of a frame's time on the Cortex-M4F, rough and meant to be high. Its scale rests on one measurement:
// the compiled RTTY flowgraph took 1.4 ms (168,000 cycles) a frame on an RT-950 Pro; this says 199,000.
const FRAME_CYCLES: u32 = 8_000;
const BLOCK_CYCLES: u32 = 600;
/// A sample through a simple block.
const SAMPLE_CYCLES: u32 = 48;
/// A filter's multiply and add.
const MAC_CYCLES: u32 = 12;
/// A double-precision multiply and add, in software.
const F64_CYCLES: u32 = 400;

/// A block's needs for `n` input samples, its settings checked: `None` when they don't hold.
fn need(b: &Block, n: usize, coefs: usize) -> Option<Need> {
    // a size or a count: 1 to 65,535
    let size = |i: usize| Some(b.n(i)).filter(|v| (1..=0xFFFF).contains(v));
    // coefficients inside the file's
    let taps = |at: usize, len: usize| b.n(at).checked_add(len).filter(|&end| end <= coefs);
    let macs = |out: usize, nt: usize| u32::try_from(out.checked_mul(nt)?).ok()?.checked_mul(MAC_CYCLES);
    let (mut out, mut words, mut floats, mut fixed) = (n, 0, 0, 0u32);
    let mut per = SAMPLE_CYCLES; // for a sample in
    match b.op {
        op::ADD | op::SUB | op::MULTIPLY | op::DIVIDE => per *= b.n_in as u32,
        op::ABS | op::MULTIPLY_CONST | op::ADD_CONST => {}
        op::THRESHOLD | op::AGC => floats = 1,
        op::DELAY => (words, floats) = (1, size(0)?),
        op::FIR => {
            let (nt, dec) = (size(0)?, size(1)?);
            taps(2, nt)?;
            if n % dec != 0 {
                return None;
            }
            (out, words, floats) = (n / dec, 2, nt);
            fixed = macs(out, nt)?;
        }
        op::INTERP_FIR => {
            let (npb, i) = (size(0)?, size(1)?);
            taps(2, npb.checked_mul(i)?)?;
            (out, words, floats) = (n.checked_mul(i)?, 1, npb);
            fixed = macs(out, npb)?;
        }
        op::RESAMPLER => {
            let (npb, i, d) = (size(0)?, size(1)?, size(2)?);
            taps(3, npb.checked_mul(i)?)?;
            let up = n.checked_mul(i)?;
            if up % d != 0 {
                return None;
            }
            out = up / d;
            // its queue: the leading zeros, a frame, and what one input adds
            let queue = ((npb - 1).checked_mul(i)? / d).checked_add(out)?.checked_add(i + 2)?;
            (words, floats) = (5, queue.checked_add(npb)?);
            fixed = macs(out, npb)?;
            per *= 2;
        }
        op::IIR => {
            let (ff, fb) = (size(0)?, size(1)?);
            if b.p.len() != 2 + 2 * (ff + fb) {
                return None;
            }
            (words, floats) = (2 + 2 * fb, ff);
            per = F64_CYCLES * (ff + fb) as u32;
        }
        op::SINGLE_POLE => {
            floats = 1;
            per = 2 * F64_CYCLES;
        }
        op::MOVING_AVERAGE => (words, floats) = (2, size(0)? + 1),
        op::DC_BLOCKER => {
            let (d, long) = (size(0)?, b.n(1));
            if long > 1 {
                return None;
            }
            let stages = 2 + 2 * long;
            (words, floats) = (2 * stages + 1, stages * (d + 1) + (1 + long) * (d - 1));
            per *= 1 + stages as u32;
        }
        op::SIG_SOURCE => {
            if b.p[0] > 5 {
                return None;
            }
            (out, words) = (size(5)?, 1);
            fixed = 2 * SAMPLE_CYCLES * out as u32;
        }
        op::SAMPLES => out = 0,
        op::RTTY_TEXT => {
            // each bit after the one before, the first after the start
            if b.p[0] == 0 || b.p[..7].windows(2).any(|v| v[0] >= v[1]) || b.p[6] > 60_000 || b.p[8] > 1 || !share(b.f(7)) {
                return None;
            }
            out = 0;
        }
        op::CW_TEXT => {
            let (fs, lo, hi) = (b.f(0), b.f(2), b.f(3));
            if !((100.0..=20_000.0).contains(&fs) && share(b.f(1)) && lo >= 1.0 && hi > lo && hi <= fs / 5.0) {
                return None;
            }
            out = 0;
            per *= 8;
        }
        op::PSK_TEXT => {
            if !(8..=16).contains(&b.p[0]) || !share(b.f(1)) {
                return None;
            }
            (out, floats) = (0, PSK_MEM);
            per *= 280; // PSK31 took 1.07 ms (128,000 cycles) a frame on the radio; this makes it 137,000
        }
        _ => return None,
    }
    let cycles = per.checked_mul(n as u32)?.checked_add(fixed)?.checked_add(BLOCK_CYCLES)?;
    Some(Need { out, words, floats, cycles })
}

/// A quality: between 0 and 1 (not NaN).
fn share(q: f32) -> bool {
    q > 0.0 && q < 1.0
}

impl<const W: usize, const F: usize> Default for Plugin<W, F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const W: usize, const F: usize> Plugin<W, F> {
    pub const fn new() -> Self {
        assert!(W <= 0xFFFF && F <= 0xFFFF);
        Plugin {
            loaded: false,
            name: [0; NAME],
            frame: 0,
            blocks: 0,
            nbufs: 0,
            prog: 0,
            coefs: 0,
            bufs_at: 0,
            buf: [(0, 0); BUFS],
            w: [0; W],
            f: [0.0; F],
            sink: Sink::None,
            used: Use { words: 0, floats: 0, cycles: 0 },
        }
    }

    pub fn loaded(&self) -> bool {
        self.loaded
    }

    /// Its name for the screen (empty: none loaded).
    pub fn name(&self) -> &[u8] {
        let n = if self.loaded { self.name.iter().position(|&c| c == 0).unwrap_or(NAME) } else { 0 };
        &self.name[..n]
    }

    pub fn used(&self) -> Use {
        self.used
    }

    /// The file `read(offset, bytes)` gives, in place of what was loaded: ready to run from its start, or refused and
    /// nothing loaded.
    pub fn load(&mut self, lim: &Limits, read: &mut dyn FnMut(u32, &mut [u8]) -> bool) -> Result<(), Error> {
        self.loaded = false;
        self.sink = Sink::None;
        self.copy(lim, read)?;
        self.check(lim)?;
        self.start();
        self.loaded = true;
        Ok(())
    }

    /// The file into `w` and `f`, its header and CRC checked.
    fn copy(&mut self, lim: &Limits, read: &mut dyn FnMut(u32, &mut [u8]) -> bool) -> Result<(), Error> {
        let mut h = [0u8; HEADER];
        if !read(0, &mut h) || h[..4] != MAGIC {
            return Err(Error::File);
        }
        let u16_at = |i: usize| u16::from_le_bytes([h[i], h[i + 1]]);
        let u32_at = |i: usize| u32::from_le_bytes([h[i], h[i + 1], h[i + 2], h[i + 3]]);
        if u16_at(4) != FORMAT || u16_at(6) != 0 {
            return Err(Error::Format);
        }
        let (prog, coefs) = (u16_at(40) as usize, u16_at(42) as usize);
        if u32_at(8) as usize != HEADER - 16 + 4 * (prog + coefs) {
            return Err(Error::File);
        }
        if prog > W || coefs > F {
            return Err(Error::Room);
        }
        let mut crc = crc32(!0, &h[16..]);
        let mut b = [0u8; 64];
        let mut i = 0;
        while i < prog + coefs {
            let b = &mut b[..4 * (prog + coefs - i).min(16)];
            if !read((HEADER + 4 * i) as u32, b) {
                return Err(Error::File);
            }
            crc = crc32(crc, b);
            for v in b.chunks_exact(4) {
                let v = u32::from_le_bytes([v[0], v[1], v[2], v[3]]);
                if i < prog {
                    self.w[i] = v;
                } else {
                    self.f[i - prog] = f32::from_bits(v);
                }
                i += 1;
            }
        }
        if !crc != u32_at(12) {
            return Err(Error::Crc);
        }
        self.name.copy_from_slice(&h[16..32]);
        let end = self.name.iter().position(|&c| c == 0).unwrap_or(NAME);
        if end == 0 || !self.name[..end].iter().all(|c| (b' '..=b'~').contains(c)) {
            return Err(Error::File);
        }
        (self.frame, self.blocks, self.nbufs) = (u16_at(36), h[38], h[39]);
        (self.prog, self.coefs) = (prog as u16, coefs as u16);
        if u32_at(32) != lim.rate_hz || self.frame != lim.frame || self.frame == 0 {
            return Err(Error::Rate);
        }
        Ok(())
    }

    /// Everything [`Plugin::process`] relies on, and the memory laid out.
    fn check(&mut self, lim: &Limits) -> Result<(), Error> {
        let (prog, coefs, nbufs) = (self.prog as usize, self.coefs as usize, self.nbufs as usize);
        if nbufs > BUFS || nbufs > prog || self.blocks == 0 || self.blocks as usize > BLOCKS {
            return Err(Error::Room);
        }
        let mut total = 0usize;
        for (b, &n) in self.buf.iter_mut().zip(&self.w[..nbufs]) {
            let n = n as usize;
            if n == 0 || n > F - total {
                return Err(Error::Room);
            }
            *b = (total as u16, n as u16);
            total += n;
        }
        let (mut words, mut floats, mut cycles) = (prog, coefs, FRAME_CYCLES);
        let mut count = [0usize; BUFS]; // samples in each buffer by now; 0: not written yet
        let mut at = nbufs;
        for i in 0..self.blocks {
            let bad = Error::Block(i);
            let b = block(&self.w[..prog], at).ok_or(bad)?;
            let settings = match SETTINGS.iter().find(|s| s.0 == b.op) {
                _ if b.op == op::SAMPLES && !lim.samples => return Err(Error::Unknown(i, b.op)),
                Some(s) => b.p.len() == s.1,
                None if b.op == op::IIR => b.p.len() >= 2,
                None => return Err(Error::Unknown(i, b.op)),
            };
            let inputs = match b.op {
                op::ADD | op::SUB | op::MULTIPLY | op::DIVIDE => (1..=4).contains(&b.n_in),
                op::SIG_SOURCE => b.n_in == 0,
                op::PSK_TEXT => b.n_in == 2,
                _ => b.n_in == 1,
            };
            let sink = b.op >= op::SAMPLES;
            if !settings || !inputs || sink != (i + 1 == self.blocks) {
                return Err(bad);
            }
            // every input written, all the same length, and none of them the output
            let mut n = 0;
            for &s in &b.inp[..b.n_in] {
                let c = if s == INPUT { self.frame as usize } else { *count.get(s as usize).ok_or(bad)? };
                if c == 0 || n != 0 && c != n || !sink && s as usize == b.out {
                    return Err(bad);
                }
                n = c;
            }
            let r = need(&b, n, coefs).ok_or(bad)?;
            if !sink {
                if b.out >= nbufs || r.out == 0 || r.out > self.buf[b.out].1 as usize {
                    return Err(bad);
                }
                count[b.out] = r.out;
            }
            words = words.checked_add(r.words).filter(|&n| n <= W).ok_or(Error::Room)?;
            floats = floats.checked_add(r.floats).filter(|&n| n <= F - total).ok_or(Error::Room)?;
            cycles = cycles.saturating_add(r.cycles);
            at = b.next;
        }
        if at != prog {
            return Err(Error::Block(self.blocks));
        }
        if floats > F - total {
            return Err(Error::Room);
        }
        if cycles > lim.cycles {
            return Err(Error::Slow(cycles));
        }
        self.bufs_at = floats as u16;
        self.used = Use { words, floats: floats + total, cycles };
        Ok(())
    }

    /// Everything cleared, then the counters and samples that don't start at zero, and the sink. After `check`.
    fn start(&mut self) {
        let (prog, ints) = self.w.split_at_mut(self.prog as usize);
        ints.fill(0);
        let (coefs, state) = self.f.split_at_mut(self.coefs as usize);
        state.fill(0.0);
        let mut count = [0usize; BUFS];
        let (mut at, mut wi, mut fi) = (self.nbufs as usize, 0, 0);
        for _ in 0..self.blocks {
            let Some(b) = block(prog, at) else { return };
            let Some(r) = need(&b, samples(&b, &count, self.frame), coefs.len()) else { return };
            match b.op {
                op::THRESHOLD | op::AGC => state[fi] = b.f(2),
                op::SIG_SOURCE => ints[wi] = b.p[1],
                op::RESAMPLER => ints[wi + 4] = ((b.n(0) - 1) * b.n(1) / b.n(2)) as u32,
                op::SAMPLES => self.sink = Sink::Samples,
                op::RTTY_TEXT => {
                    let at = core::array::from_fn(|i| b.p[i] as u16);
                    self.sink = Sink::Rtty(RttyTextSink::new(at, b.f(7), b.p[8] != 0));
                }
                op::CW_TEXT => {
                    self.sink = Sink::Cw(CwTextSink::new(b.f(0) as f64, b.f(1), b.f(2) as f64, b.f(3) as f64));
                }
                op::PSK_TEXT => self.sink = Sink::Psk(PskCore::new(b.p[0] as u16, b.f(1))),
                _ => {}
            }
            if b.op < op::SAMPLES {
                count[b.out] = r.out;
            }
            (at, wi, fi) = (b.next, wi + r.words, fi + r.floats);
        }
    }

    /// One frame: `input` (the frame's length; another does nothing), the characters decoded to `text`.
    pub fn process(&mut self, input: &[f32], text: &mut dyn FnMut(u8)) {
        self.run(input, text, &mut |_| {});
    }

    /// [`Plugin::process`], with a [`op::SAMPLES`] sink's samples to `samples_out`.
    pub fn run(&mut self, input: &[f32], text: &mut dyn FnMut(u8), samples_out: &mut dyn FnMut(&[f32])) {
        if !self.loaded || input.len() != self.frame as usize {
            return;
        }
        let (prog, mut ints) = self.w.split_at_mut(self.prog as usize);
        let (coefs, rest) = self.f.split_at_mut(self.coefs as usize);
        let (mut state, bufs) = rest.split_at_mut((self.bufs_at - self.coefs) as usize);
        let places = &self.buf;
        let range = |s: usize, n: usize| places[s].0 as usize..places[s].0 as usize + n;
        let mut count = [0usize; BUFS];
        let mut at = self.nbufs as usize;
        for _ in 0..self.blocks {
            let Some(b) = block(prog, at) else { return };
            at = b.next;
            let n = samples(&b, &count, self.frame);
            let Some(r) = need(&b, n, coefs.len()) else { return };
            let (w, more) = ints.split_at_mut(r.words);
            ints = more;
            let (f, more) = state.split_at_mut(r.floats);
            state = more;
            if b.op >= op::SAMPLES {
                let from = |k: usize| if b.inp[k] == INPUT { input } else { &bufs[range(b.inp[k] as usize, n)] };
                let x = from(0);
                match &mut self.sink {
                    Sink::Rtty(s) => s.work(x, text),
                    Sink::Cw(s) => s.work(x, text),
                    Sink::Psk(s) => s.work(f, x, from(1), text),
                    Sink::Samples => samples_out(x),
                    Sink::None => {}
                }
                return;
            }
            let out = range(b.out, r.out);
            count[b.out] = r.out;
            if b.op == op::SIG_SOURCE {
                sig_source(&b, &mut w[0], &mut bufs[out]);
                continue;
            }
            for (k, &s) in b.inp[..b.n_in].iter().enumerate() {
                if s == INPUT {
                    work(&b, k, coefs, w, f, input, &mut bufs[out.clone()]);
                } else if let Ok([x, y]) = bufs.get_disjoint_mut([range(s as usize, n), out.clone()]) {
                    // always: an input is never the output (checked), and buffers don't overlap
                    work(&b, k, coefs, w, f, x, y);
                }
            }
        }
    }
}

/// A block's input samples a frame (0: it has no input).
fn samples(b: &Block, count: &[usize; BUFS], frame: u16) -> usize {
    match b.inp[0] {
        _ if b.n_in == 0 => 0,
        INPUT => frame as usize,
        s => count[s as usize],
    }
}

/// A ring of the last `h.len()` samples, as [`crate::History`].
#[inline(always)]
fn push(h: &mut [f32], pos: &mut u32, x: f32) {
    h[*pos as usize] = x;
    *pos += 1;
    if *pos as usize == h.len() {
        *pos = 0;
    }
}

#[inline(always)]
fn dot_rev(h: &[f32], pos: u32, rtaps: &[f32]) -> f32 {
    let split = h.len() - pos as usize;
    dot(&rtaps[..split], &h[pos as usize..]) + dot(&rtaps[split..], &h[..pos as usize])
}

/// As the blocks' running sum: `h` the samples, then the sum; `w` the place, and the samples since the sum was made.
#[inline(always)]
fn running_sum(h: &mut [f32], w: &mut [u32], x: f32) -> f32 {
    let (ring, sum) = h.split_at_mut(h.len() - 1);
    let old = ring[w[0] as usize];
    push(ring, &mut w[0], x);
    w[1] += 1;
    if w[1] >= 4096 {
        w[1] = 0;
        sum[0] = ring.iter().sum();
    } else {
        sum[0] += x - old;
    }
    sum[0]
}

#[inline(always)]
fn each(x: &[f32], y: &mut [f32], mut f: impl FnMut(f32) -> f32) {
    for (o, &v) in y.iter_mut().zip(x) {
        *o = f(v);
    }
}

/// A block's `k`th input `x` into its output `y`: the same arithmetic as the block in [`crate::blocks`], in the same
/// order, so the same bits. `w`, `f`: its counters and samples.
fn work(b: &Block, k: usize, coefs: &[f32], w: &mut [u32], f: &mut [f32], x: &[f32], y: &mut [f32]) {
    match b.op {
        op::ADD | op::SUB | op::MULTIPLY | op::DIVIDE if k == 0 => y.copy_from_slice(x),
        op::ADD => y.iter_mut().zip(x).for_each(|(o, v)| *o += v),
        op::SUB => y.iter_mut().zip(x).for_each(|(o, v)| *o -= v),
        op::MULTIPLY => y.iter_mut().zip(x).for_each(|(o, v)| *o *= v),
        op::DIVIDE => y.iter_mut().zip(x).for_each(|(o, v)| *o /= v),
        op::ABS => each(x, y, libm::fabsf),
        op::MULTIPLY_CONST => {
            let k = b.f(0);
            each(x, y, |v| v * k);
        }
        op::ADD_CONST => {
            let k = b.f(0);
            each(x, y, |v| v + k);
        }
        op::THRESHOLD => {
            let (lo, hi) = (b.f(0), b.f(1));
            each(x, y, |v| {
                if v > hi {
                    f[0] = 1.0;
                } else if v < lo {
                    f[0] = 0.0;
                }
                f[0]
            });
        }
        op::DELAY => each(x, y, |v| {
            let d = f[w[0] as usize];
            push(f, &mut w[0], v);
            d
        }),
        op::FIR => {
            let (rtaps, dec) = (&coefs[b.n(2)..b.n(2) + b.n(0)], b.p[1]);
            let mut out = y.iter_mut();
            for &v in x {
                push(f, &mut w[0], v);
                if w[1] == 0 {
                    if let Some(o) = out.next() {
                        *o = dot_rev(f, w[0], rtaps);
                    }
                }
                w[1] += 1;
                if w[1] == dec {
                    w[1] = 0;
                }
            }
        }
        op::INTERP_FIR => {
            let (npb, i) = (b.n(0), b.n(1));
            let branches = &coefs[b.n(2)..b.n(2) + npb * i];
            for (o, &v) in y.chunks_exact_mut(i).zip(x) {
                push(f, &mut w[0], v);
                for (o, r) in o.iter_mut().zip(branches.chunks_exact(npb)) {
                    *o = dot_rev(f, w[0], r);
                }
            }
        }
        op::RESAMPLER => {
            // w: the ring's place, inputs seen (up to a branch's taps), the branch, the queue's head and length
            let (npb, i, d) = (b.n(0), b.p[1], b.p[2]);
            let branches = &coefs[b.n(3)..b.n(3) + npb * b.n(1)];
            let (h, q) = f.split_at_mut(npb);
            for &v in x {
                push(h, &mut w[0], v);
                if (w[1] as usize) < npb {
                    w[1] += 1;
                    if (w[1] as usize) < npb {
                        continue;
                    }
                }
                while w[2] < i {
                    let from = w[2] as usize * npb;
                    let tail = (w[3] + w[4]) as usize % q.len();
                    q[tail] = dot_rev(h, w[0], &branches[from..from + npb]);
                    w[4] += 1;
                    w[2] += d;
                }
                w[2] -= i;
            }
            debug_assert!(w[4] as usize <= q.len() && w[4] as usize >= y.len());
            for o in y {
                *o = q[w[3] as usize];
                w[3] = (w[3] + 1) % q.len() as u32;
                w[4] = w[4].saturating_sub(1);
            }
        }
        op::IIR => {
            // w: the inputs' place, the outputs', then the outputs (f64, two words)
            let (nff, nfb) = (b.n(0), b.n(1));
            let (ff, fb) = b.p[2..].split_at(2 * nff);
            let (pos, yh) = w.split_at_mut(2);
            let back = |p: u32, n: usize| if p == 0 { n as u32 - 1 } else { p - 1 };
            each(x, y, |v| {
                pos[0] = back(pos[0], nff);
                f[pos[0] as usize] = v;
                let mut acc = 0.0f64;
                let mut at = pos[0] as usize;
                for k in 0..nff {
                    acc += f64_at(ff, 2 * k) * f[at] as f64;
                    at = if at + 1 == nff { 0 } else { at + 1 };
                }
                if nfb > 1 {
                    let mut at = pos[1] as usize;
                    for k in 1..nfb {
                        acc += f64_at(fb, 2 * k) * f64_at(yh, 2 * at);
                        at = if at + 1 == nfb { 0 } else { at + 1 };
                    }
                    pos[1] = back(pos[1], nfb);
                    let (to, bits) = (2 * pos[1] as usize, acc.to_bits());
                    (yh[to], yh[to + 1]) = (bits as u32, (bits >> 32) as u32);
                }
                acc as f32
            });
        }
        op::SINGLE_POLE => {
            let a = f64_at(b.p, 0);
            let rest = 1.0 - a;
            each(x, y, |v| {
                f[0] = (a * v as f64 + rest * f[0] as f64) as f32;
                f[0]
            });
        }
        op::MOVING_AVERAGE => {
            let scale = b.f(1);
            each(x, y, |v| running_sum(f, w, v) * scale);
        }
        op::DC_BLOCKER => {
            let d = b.n(0);
            let stages = 2 + 2 * b.n(1);
            let (sums, delay) = f.split_at_mut(stages * (d + 1));
            let (sw, dw) = w.split_at_mut(2 * stages);
            let inv = 1.0 / d as f32;
            each(x, y, |v| {
                let mut a = v;
                for (h, w) in sums.chunks_exact_mut(d + 1).zip(sw.chunks_exact_mut(2)) {
                    a = running_sum(h, w, a) * inv;
                }
                let mut was = v;
                if !delay.is_empty() {
                    was = delay[dw[0] as usize];
                    push(delay, &mut dw[0], v);
                }
                was - a
            });
        }
        op::AGC => {
            let (rate, reference, most) = (b.f(0), b.f(1), b.f(3));
            each(x, y, |v| {
                let o = v * f[0];
                f[0] += rate * (reference - libm::fabsf(o));
                if most > 0.0 && f[0] > most {
                    f[0] = most;
                }
                o
            });
        }
        _ => {}
    }
}

fn sig_source(b: &Block, phase: &mut u32, y: &mut [f32]) {
    const PI: f32 = core::f32::consts::PI;
    let (wave, inc, ampl, offset) = (b.p[0], b.p[2], b.f(3), b.f(4));
    for o in y {
        let ph = *phase as i32;
        let p = ph as f32 * (PI / 2_147_483_648.0); // [-pi, pi)
        let v = match wave {
            1 => ampl * sin_phase(ph),
            2 => ampl * sin_phase(ph.wrapping_add(1 << 30)),
            3 if ph >= 0 => 0.0,
            4 => ampl * (1.0 - libm::fabsf(p) / PI),
            5 => ampl * (p / (2.0 * PI) + 0.5),
            _ => ampl,
        };
        *o = v + offset;
        *phase = phase.wrapping_add(inc);
    }
}

/// zlib's CRC-32, without its first and last inversion.
fn crc32(mut c: u32, b: &[u8]) -> u32 {
    for &x in b {
        c ^= x as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { c >> 1 ^ 0xEDB8_8320 } else { c >> 1 };
        }
    }
    c
}
