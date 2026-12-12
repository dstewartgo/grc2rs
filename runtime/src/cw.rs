//! Morse (CW) to text, for flowgraphs that end in a display.

/// Marks held while the speed isn't known, and the fewest that can tell it.
const HOLD: usize = 16;
const MIN: usize = 8;

/// By code: a 1, then 0 for each dot and 1 for each dash. 0: not Morse, printed as `_`.
static TABLE: [u8; 128] = table();

const fn table() -> [u8; 128] {
    const M: &[(u8, &[u8])] = &[
        (b'A', b".-"), (b'B', b"-..."), (b'C', b"-.-."), (b'D', b"-.."), (b'E', b"."), (b'F', b"..-."), (b'G', b"--."),
        (b'H', b"...."), (b'I', b".."), (b'J', b".---"), (b'K', b"-.-"), (b'L', b".-.."), (b'M', b"--"), (b'N', b"-."),
        (b'O', b"---"), (b'P', b".--."), (b'Q', b"--.-"), (b'R', b".-."), (b'S', b"..."), (b'T', b"-"), (b'U', b"..-"),
        (b'V', b"...-"), (b'W', b".--"), (b'X', b"-..-"), (b'Y', b"-.--"), (b'Z', b"--.."), (b'0', b"-----"),
        (b'1', b".----"), (b'2', b"..---"), (b'3', b"...--"), (b'4', b"....-"), (b'5', b"....."), (b'6', b"-...."),
        (b'7', b"--..."), (b'8', b"---.."), (b'9', b"----."), (b'.', b".-.-.-"), (b',', b"--..--"), (b'?', b"..--.."),
        (b'/', b"-..-."), (b'=', b"-...-"), (b'+', b".-.-."), (b'-', b"-....-"), (b'(', b"-.--."), (b')', b"-.--.-"),
        (b'\'', b".----."), (b'"', b".-..-."), (b':', b"---..."), (b'@', b".--.-."), (b'!', b"-.-.--"), (b'*', b"...-.-"),
    ];
    let mut t = [0u8; 128];
    let mut i = 0;
    while i < M.len() {
        let (mut c, mut k) = (1usize, 0);
        while k < M[i].1.len() {
            c = c * 2 + (M[i].1[k] == b'-') as usize;
            k += 1;
        }
        t[c] = M[i].0;
        i += 1;
    }
    t
}

/// `grrt_cw_text_sink`: the power of a keyed tone in, text out. The speed is found and followed.
///
/// The key-down and key-up levels are tracked and the key read halfway between them, so the strength doesn't matter.
/// Marks are held until the newest eight or more are Morse at one speed (two lengths about 3 to 1, gaps a dot) and the
/// level is plainly one or the other (`quality`; noise stays below it): then they print, and each character after as
/// it ends. Marks that stop fitting, or a poor level, stop the printing: an open channel's noise stays off the
/// display. `gr-grrt/python/grrt/cw.py` is the same receiver for GNU Radio, the arithmetic in the same order.
pub struct CwTextSink {
    need: f32,
    dot_min: f32,
    dot_max: f32,
    k_lvl: f32,
    k_decay: f32,
    k_q: f32,
    line: u16,
    hi: f32,
    lo: f32,
    q: f32,
    raw: bool,
    down: bool,
    len: u16,
    cnt: u16,
    deb: u16,
    locked: bool,
    dot: f32,
    miss: f32,
    /// (gap before, mark), in samples.
    held: [(u16, u16); HOLD],
    n: u8,
    gap: u16,
    code: u8,
    ended: bool,
    spaced: bool,
    lined: bool,
}

const fn max2(v: f32) -> u16 {
    if v as u16 > 2 { v as u16 } else { 2 }
}

fn abs(x: f32) -> f32 {
    if x < 0.0 { -x } else { x }
}

impl CwTextSink {
    pub const fn new(samp_rate: f64, quality: f32, min_wpm: f64, max_wpm: f64) -> Self {
        let dot_min = (0.8 * 1.2 / max_wpm * samp_rate) as f32;
        Self {
            need: quality,
            dot_min,
            dot_max: (1.25 * 1.2 / min_wpm * samp_rate) as f32,
            k_lvl: (1.0 / (0.04 * samp_rate)) as f32,
            k_decay: (1.0 / (4.0 * samp_rate)) as f32,
            k_q: (1.0 / (0.6 * samp_rate)) as f32,
            line: (3.0 * samp_rate) as u16,
            hi: 0.0,
            lo: 0.0,
            q: 0.0,
            raw: false,
            down: false,
            len: 0,
            cnt: 0,
            deb: max2(dot_min / 3.0),
            locked: false,
            dot: 0.0,
            miss: 0.0,
            held: [(0, 0); HOLD],
            n: 0,
            gap: 0,
            code: 1,
            ended: true,
            spaced: true,
            lined: true,
        }
    }

    pub fn work(&mut self, inp: &[f32], out: &mut dyn FnMut(u8)) {
        for &x in inp {
            // the power can come a rounding error below zero in silence (a running sum); NaN is silence too
            self.sample(if x > 0.0 { libm::sqrtf(x) } else { 0.0 }, out);
        }
    }

    fn sample(&mut self, a: f32, out: &mut dyn FnMut(u8)) {
        let span = self.hi - self.lo;
        let mid = self.lo + span * 0.5;
        let lim = if self.raw { mid - span * 0.1 } else { mid + span * 0.1 };
        self.raw = a > lim;
        if self.raw {
            self.hi += (a - self.hi) * self.k_lvl;
        } else {
            self.lo += (a - self.lo) * self.k_lvl;
            self.hi -= (self.hi - self.lo) * self.k_decay;
        }
        let mut soft = 0.0;
        if span > 0.0 {
            soft = abs(a - mid) / (span * 0.5);
            if soft > 1.0 {
                soft = 1.0;
            }
        }
        self.q += (soft - self.q) * self.k_q;
        self.len = (self.len + 1).min(60_000);
        if self.raw == self.down {
            self.cnt = 0;
        } else {
            self.cnt += 1;
            if self.cnt >= self.deb {
                // the key moved `cnt` samples ago
                let n = self.len - self.cnt;
                (self.down, self.len, self.cnt) = (self.raw, self.cnt, 0);
                if self.down {
                    self.gap = n;
                } else {
                    self.mark(n, out);
                }
            }
        }
        if !self.down {
            let n = self.len - self.cnt;
            if self.locked {
                self.space(n, out);
                if n > self.line {
                    // the next one may be another sender: the speed found again, nothing lost
                    (self.locked, self.n) = (false, 0);
                }
            } else if self.n >= 3 && self.dot > 0.0 && n as f32 > self.dot * 5.0 && self.as_before() {
                self.print_held(0, out); // a short reply, at the last speed
            }
        }
    }

    fn mark(&mut self, n: u16, out: &mut dyn FnMut(u8)) {
        if !self.locked {
            self.held[self.n as usize] = (self.gap, n);
            self.n += 1;
            if let Some(from) = self.lock() {
                self.print_held(from, out);
            } else if self.n as usize == HOLD {
                self.held.copy_within(1.., 0);
                self.n -= 1;
            }
            return;
        }
        self.element(n);
        let m = n as f32;
        let est = if m > self.dot * 2.0 { m / 3.0 } else { m };
        self.miss += (abs(est - self.dot) / self.dot - self.miss) * 0.15;
        self.dot += (est - self.dot) * 0.15;
        if self.miss > 0.3 || self.q < self.need || self.dot < self.dot_min || self.dot > self.dot_max {
            (self.locked, self.n, self.deb, self.dot) = (false, 0, max2(self.dot_min / 3.0), 0.0);
        }
    }

    fn print_held(&mut self, from: usize, out: &mut dyn FnMut(u8)) {
        (self.code, self.ended, self.spaced) = (1, true, true);
        for i in from..self.n as usize {
            let (g, m) = self.held[i];
            self.space(g, out);
            self.element(m);
        }
        self.n = 0;
    }

    /// Whether the held marks, too few to tell a speed, are Morse at the last one.
    fn as_before(&mut self) -> bool {
        if self.q < self.need {
            return false;
        }
        let (mut miss, mut k) = (0f32, 0u32);
        for (i, &(g, m)) in self.held[..self.n as usize].iter().enumerate() {
            let (g, m) = (g as f32, m as f32);
            miss += abs(if m > self.dot * 2.0 { m / 3.0 } else { m } - self.dot);
            k += 1;
            if i > 0 && g < self.dot * 2.0 {
                miss += abs(g - self.dot);
                k += 1;
            }
        }
        miss /= k as f32 * self.dot;
        if miss > 0.2 {
            return false;
        }
        (self.miss, self.locked) = (miss, true);
        true
    }

    /// Whether the held marks, or the newest `MIN` or more of them, are Morse at one speed: the first to print.
    fn lock(&mut self) -> Option<usize> {
        if self.q < self.need {
            return None;
        }
        let n = self.n as usize;
        let mut i = (0..(n + 1).saturating_sub(MIN)).find(|&i| self.fits(i, n))?;
        // a mark just before, its length off as the levels settled: still the same character's
        while i > 0 && (self.held[i].0 as f32) < self.dot * 2.0 {
            i -= 1;
        }
        Some(i)
    }

    /// Two lengths, about 3 to 1, and the short gaps a dot.
    fn fits(&mut self, from: usize, to: usize) -> bool {
        let held = &self.held[from..to];
        let (mut short, mut top) = (u16::MAX, 0);
        for &(_, m) in held {
            (short, top) = (short.min(m), top.max(m));
        }
        if (top as u32) < 2 * short as u32 {
            return false;
        }
        let cut = ((short as u32 + top as u32) / 2) as u16;
        let (mut sum, mut n) = (0u32, 0u32);
        for &(_, m) in held {
            sum += m as u32;
            n += if m >= cut { 3 } else { 1 };
        }
        let dot = sum as f32 / n as f32;
        if dot < self.dot_min || dot > self.dot_max {
            return false;
        }
        let (mut miss, mut k) = (0f32, 0u32);
        for (i, &(g, m)) in held.iter().enumerate() {
            let est = if m >= cut { m as f32 / 3.0 } else { m as f32 };
            miss += abs(est - dot);
            k += 1;
            if i > 0 && (g as f32) < dot * 2.0 {
                miss += abs(g as f32 - dot);
                k += 1;
            }
        }
        miss /= k as f32 * dot;
        if miss > 0.2 {
            return false;
        }
        (self.dot, self.miss, self.locked) = (dot, miss, true);
        self.deb = max2(dot / 4.0);
        true
    }

    fn element(&mut self, n: u16) {
        self.code = (self.code as u16 * 2 + (n as f32 > self.dot * 2.0) as u16).min(255) as u8;
        (self.ended, self.spaced, self.lined) = (false, false, false);
    }

    /// `n` samples since the key went up.
    fn space(&mut self, n: u16, out: &mut dyn FnMut(u8)) {
        let g = n as f32;
        if !self.ended && g > self.dot * 2.0 {
            let c = TABLE.get(self.code as usize).copied().unwrap_or(0);
            out(if c == 0 { b'_' } else { c });
            (self.code, self.ended) = (1, true);
        }
        if !self.spaced && g > self.dot * 5.0 {
            out(b' ');
            self.spaced = true;
        }
        if !self.lined && n > self.line {
            out(b'\n');
            self.lined = true;
        }
    }
}
