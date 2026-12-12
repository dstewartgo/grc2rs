//! PSK31 and its faster kin (BPSK, Varicode) to text, for flowgraphs that end in a display.

use crate::blocks::sin_phase;

/// Samples a bit, at most; the filter spans two bits.
const SPS: usize = 16;
const TAPS: usize = 2 * SPS;
/// The frequency search: lines of the squared signal, this many, 0.08 of the bit rate apart.
const BINS: usize = 65;
const MID: usize = BINS / 2;
/// The receiver's memory, f32s: the filter's taps; its last samples, I then Q; the search's lines (I, Q, power).
pub const PSK_MEM: usize = 3 * TAPS + 3 * BINS;

/// Varicode from space to `~`, as its bits.
static VARICODE: [u16; 95] = [
    0b1, 0b111111111, 0b101011111, 0b111110101, 0b111011011, 0b1011010101, 0b1010111011, 0b101111111, 0b11111011,
    0b11110111, 0b101101111, 0b111011111, 0b1110101, 0b110101, 0b1010111, 0b110101111, 0b10110111, 0b10111101,
    0b11101101, 0b11111111, 0b101110111, 0b101011011, 0b101101011, 0b110101101, 0b110101011, 0b110110111, 0b11110101,
    0b110111101, 0b111101101, 0b1010101, 0b111010111, 0b1010101111, 0b1010111101, 0b1111101, 0b11101011, 0b10101101,
    0b10110101, 0b1110111, 0b11011011, 0b11111101, 0b101010101, 0b1111111, 0b111111101, 0b101111101, 0b11010111,
    0b10111011, 0b11011101, 0b10101011, 0b11010101, 0b111011101, 0b10101111, 0b1101111, 0b1101101, 0b101010111,
    0b110110101, 0b101011101, 0b101110101, 0b101111011, 0b1010101101, 0b111110111, 0b111101111, 0b111111011,
    0b1010111111, 0b101101101, 0b1011011111, 0b1011, 0b1011111, 0b101111, 0b101101, 0b11, 0b111101, 0b1011011, 0b101011,
    0b1101, 0b111101011, 0b10111111, 0b11011, 0b111011, 0b1111, 0b111, 0b111111, 0b110111111, 0b10101, 0b10111, 0b101,
    0b110111, 0b1111011, 0b1101011, 0b11011111, 0b1011101, 0b111010101, 0b1010110111, 0b110111011, 0b1010110101,
    0b1011010111,
];

fn character(code: u16) -> Option<u8> {
    match code {
        0b11101 | 0b11111 => Some(b'\n'), // line feed, carriage return
        _ => VARICODE.iter().position(|&c| c == code).map(|i| b' ' + i as u8),
    }
}

const TURN: f32 = 4_294_967_296.0; // a turn, as `sin_phase` counts

/// (cos, sin) of a phase.
fn unit(p: i32) -> (f32, f32) {
    (sin_phase(p.wrapping_add(1 << 30)), sin_phase(p))
}

/// The receiver, its arrays kept by the caller ([`PSK_MEM`] f32s, zeros at the start).
///
/// The signal squared has a line at twice its carrier, whatever the data: a bank of slow averages finds it, up to
/// 1.28 of the bit rate to either side. The signal is turned to that frequency and filtered; the bits' middles are
/// where its level, which dips at each reversal, is the highest; each bit is the turn from the last middle to this one.
/// `q` is how plainly those turns are none or a half (1; noise: 0): text prints while it is above the quality, and the
/// turns' error then steers the frequency. `gr-grrt/python/grrt/psk.py` is the same receiver for GNU Radio, the
/// arithmetic in the same order.
pub struct PskCore {
    need: f32,
    sps: u16,
    ready: bool,
    locked: bool,
    pos: u16,
    /// The sample's place in the bit, where the middle is, and samples since the last.
    n: u16,
    mid: u16,
    since: u16,
    level: f32,
    /// Turns (of 2^32) a sample from the tuned centre, and the phase.
    freq: f32,
    phase: i32,
    tc: f32,
    ts: f32,
    last: (f32, f32),
    q: f32,
    far: u8,
    /// Bits since it was last locked.
    quiet: u8,
    /// The bits since the last character (the top bit set: too many), their number and the sum of their plainness.
    bits: u16,
    nbits: u8,
    plain: f32,
    lined: bool,
}

impl PskCore {
    /// `sps`: samples a bit, 8 to 16.
    pub const fn new(sps: u16, quality: f32) -> Self {
        Self {
            need: quality,
            sps,
            ready: false,
            locked: false,
            pos: 0,
            n: 0,
            mid: 0,
            since: 0,
            level: 0.0,
            freq: 0.0,
            phase: 0,
            tc: 0.0,
            ts: 0.0,
            last: (0.0, 0.0),
            q: 0.0,
            far: 0,
            quiet: 0,
            bits: 0,
            nbits: 0,
            plain: 0.0,
            lined: true,
        }
    }

    pub fn work(&mut self, mem: &mut [f32], i: &[f32], q: &[f32], out: &mut dyn FnMut(u8)) {
        if mem.len() != PSK_MEM || !(8..=SPS as u16).contains(&self.sps) {
            return;
        }
        if !self.ready {
            // a smooth bump, 1.6 bits long
            let half = 0.8 * self.sps as f32;
            for (k, t) in mem[..2 * self.sps as usize].iter_mut().enumerate() {
                let u = (k as f32 + 0.5 - self.sps as f32) / half;
                let v = 1.0 - u * u;
                *t = if v > 0.0 { v * v / self.sps as f32 } else { 0.0 };
            }
            self.ready = true;
        }
        for (&a, &b) in i.iter().zip(q) {
            let p = a * a + b * b;
            // NaN or absurd: silence
            if p < 1e12 {
                self.sample(mem, a, b, p, out);
            } else {
                self.sample(mem, 0.0, 0.0, 0.0, out);
            }
        }
    }

    fn sample(&mut self, mem: &mut [f32], a: f32, b: f32, p: f32, out: &mut dyn FnMut(u8)) {
        let sps = self.sps as f32;
        let (taps, rest) = mem.split_at_mut(TAPS);
        let (hist, bins) = rest.split_at_mut(2 * TAPS);
        self.level += (p - self.level) / (8.0 * sps);
        let (mut sr, mut si) = (0.0, 0.0);
        if self.level > 1e-20 {
            (sr, si) = ((a * a - b * b) / self.level, 2.0 * a * b / self.level);
        }
        search(bins, sps, sr, si);

        self.phase = self.phase.wrapping_sub(self.freq as i32);
        let (c, s) = unit(self.phase);
        let len = 2 * self.sps as usize;
        let at = self.pos as usize;
        (hist[at], hist[TAPS + at]) = (a * c - b * s, a * s + b * c);
        self.pos = if at + 1 == len { 0 } else { self.pos + 1 };
        let (mut yr, mut yi) = (0.0, 0.0);
        let mut j = self.pos as usize; // the oldest
        for &t in &taps[..len] {
            yr += t * hist[j];
            yi += t * hist[TAPS + j];
            j = if j + 1 == len { 0 } else { j + 1 };
        }

        let e = yr * yr + yi * yi;
        let step = TURN / sps;
        let (c, s) = unit((self.n as f32 * step) as i64 as i32);
        let k = 1.0 / (40.0 * sps);
        self.tc += (e * c - self.tc) * k;
        self.ts += (e * s - self.ts) * k;
        self.since = (self.since + 1).min(60_000);
        if self.n == self.mid && self.since > self.sps / 2 {
            self.since = 0;
            self.bit((yr, yi), bins, out);
            self.middle(step);
        }
        self.n += 1;
        if self.n == self.sps {
            self.n = 0;
        }
    }

    /// Moves the bits' middle to where the level peaks: at once while searching, else a sample a bit.
    fn middle(&mut self, step: f32) {
        let (mut best, mut top) = (0, f32::MIN);
        for k in 0..self.sps {
            let (c, s) = unit((k as f32 * step) as i64 as i32);
            let v = self.tc * c + self.ts * s;
            if v > top {
                (best, top) = (k, v);
            }
        }
        if !self.locked {
            self.mid = best;
        } else if best != self.mid {
            let ahead = (best + self.sps - self.mid) % self.sps;
            self.mid = (self.mid + if ahead <= self.sps / 2 { 1 } else { self.sps - 1 }) % self.sps;
        }
    }

    fn bit(&mut self, y: (f32, f32), bins: &[f32], out: &mut dyn FnMut(u8)) {
        let p = self.last;
        self.last = y;
        let (mut zr, mut zi) = (y.0 * p.0 + y.1 * p.1, y.1 * p.0 - y.0 * p.1);
        let m = libm::sqrtf(zr * zr + zi * zi);
        if m > 1e-20 {
            (zr, zi) = (zr / m, zi / m);
        } else {
            (zr, zi) = (0.0, 0.0);
        }
        let plain = zr * zr - zi * zi;
        self.q += (plain - self.q) / 24.0;
        // the turn's error: f32 radians a bit, in turns a sample
        let err = if zr > 0.0 { zi } else { -zi };
        let per = TURN / (core::f32::consts::TAU * self.sps as f32);
        self.freq += err * per * 0.05;

        let found = peak(bins) * 0.04 * TURN / self.sps as f32;
        let mut off = (found - self.freq) * self.sps as f32 / TURN;
        if off < 0.0 {
            off = -off;
        }
        if self.locked {
            self.quiet = 0;
            self.far = if off > 0.25 { self.far + 1 } else { 0 };
            if self.q < self.need * 0.6 || self.far > 32 {
                (self.locked, self.far, self.q) = (false, 0, 0.0);
            }
        } else {
            if off > 0.1 {
                (self.freq, self.q) = (found, 0.0);
            }
            self.quiet = (self.quiet + 1).min(200);
            self.locked = self.q > self.need;
            if self.locked && self.quiet > 24 && !self.lined {
                out(b'\n'); // another sender, or the same one later
                self.lined = true;
            }
        }

        self.bits = if self.bits & 0xF000 != 0 { 0x8000 | self.bits << 1 & 2 } else { self.bits << 1 } | (zr > 0.0) as u16;
        self.nbits = (self.nbits + 1).min(100);
        self.plain += plain;
        if self.bits & 3 == 0 {
            let (code, good) = (self.bits >> 2, self.plain > self.need * 0.6 * self.nbits as f32);
            (self.bits, self.nbits, self.plain) = (0, 0, 0.0);
            if self.locked && good {
                if let Some(c) = character(code) {
                    if c != b'\n' || !self.lined {
                        out(c);
                    }
                    self.lined = c == b'\n';
                }
            }
        }
    }
}

/// The squared signal's lines: each a slow average of it, turned to the line's frequency.
fn search(bins: &mut [f32], sps: f32, sr: f32, si: f32) {
    let (re, rest) = bins.split_at_mut(BINS);
    let (im, pw) = rest.split_at_mut(BINS);
    let step = 0.08 * TURN / sps;
    let (dc, ds) = unit(step as i64 as i32);
    let (mut c, mut s) = unit((-(MID as f32) * step) as i64 as i32);
    let keep = 1.0 - 1.0 / (4.0 * sps);
    let slow = 1.0 / (16.0 * sps);
    for k in 0..BINS {
        let r = (re[k] * c - im[k] * s) * keep + sr;
        let i = (re[k] * s + im[k] * c) * keep + si;
        (re[k], im[k]) = (r, i);
        pw[k] += (r * r + i * i - pw[k]) * slow;
        (c, s) = (c * dc - s * ds, c * ds + s * dc);
    }
}

/// The strongest line, in lines from the middle, between them by its neighbours.
fn peak(bins: &[f32]) -> f32 {
    let pw = &bins[2 * BINS..];
    let mut k = 1;
    for j in 2..BINS - 1 {
        if pw[j] > pw[k] {
            k = j;
        }
    }
    let (a, b, c) = (pw[k - 1], pw[k], pw[k + 1]);
    let d = a - 2.0 * b + c;
    let mut x = k as f32 - MID as f32;
    if d < 0.0 && b >= a && b >= c {
        x += 0.5 * (a - c) / d;
    }
    x
}

/// `grrt_psk_text_sink`: a BPSK signal's I and Q in, text out.
pub struct PskTextSink {
    core: PskCore,
    mem: [f32; PSK_MEM],
}

impl PskTextSink {
    pub const fn new(sps: u16, quality: f32) -> Self {
        Self { core: PskCore::new(sps, quality), mem: [0.0; PSK_MEM] }
    }

    pub fn work(&mut self, i: &[f32], q: &[f32], out: &mut dyn FnMut(u8)) {
        self.core.work(&mut self.mem, i, q, out);
    }
}
