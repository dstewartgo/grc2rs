//! Text-ending blocks: a flowgraph that ends in one of these gives characters for a display, not speaker audio.

/// ITA2 (Baudot) letters and US figures by code (first bit sent = bit 0). 0: prints nothing.
const LTRS: &[u8; 32] = b"\0E\nA SIU\0DRJNFCKTZLWHYPQOBG\0MXV\0";
const FIGS: &[u8; 32] = b"\x003\n- \x0087\0$4',!:(5\")2#6019?&\0./;\0";
const FIGS_CODE: u8 = 27;
const LTRS_CODE: u8 = 31;
/// No character held.
const NONE: u8 = 0xFF;

/// `grrt_rtty_text_sink`: soft bits in (+1 mark, -1 space, near 0 when unsure), ITA2 text out.
///
/// An asynchronous receiver: a fall through zero starts a character, whose start bit, five data bits and stop bit
/// are read at `at` (samples after the fall). A character counts when its start and stop bits are right and the
/// mean |soft bit| over the seven reaches `quality`; noise alone averages 0.5. Printing starts with two good
/// characters in a row (the first is held until the second), and stops at a bad one, so an open channel's noise
/// stays off the display. `gr-grrt/python/grrt/rtty.py` is the same receiver for GNU Radio.
pub struct RttyTextSink {
    at: [u16; 7],
    need: f32,
    usos: bool,
    prev: f32,
    /// Samples since the fall; `k`: the next bit to read, 7 when waiting for a fall.
    t: u16,
    k: u8,
    code: u8,
    sum: f32,
    locked: bool,
    held: u8,
    figs: bool,
}

impl RttyTextSink {
    /// `quality` is the mean needed; it is compared as a sum over the seven bits.
    pub const fn new(at: [u16; 7], quality: f32, usos: bool) -> Self {
        Self { at, need: quality * 7.0, usos, prev: 0.0, t: 0, k: 7, code: 0, sum: 0.0, locked: false, held: NONE, figs: false }
    }

    pub fn work(&mut self, inp: &[f32], out: &mut dyn FnMut(u8)) {
        for &x in inp {
            if self.k == 7 {
                if self.prev > 0.0 && x <= 0.0 {
                    (self.t, self.k, self.code, self.sum) = (0, 0, 0, 0.0);
                }
            } else {
                self.t += 1;
                if self.t == self.at[self.k as usize] {
                    self.bit(x, out);
                }
            }
            self.prev = x;
        }
    }

    fn bit(&mut self, x: f32, out: &mut dyn FnMut(u8)) {
        let mark = x > 0.0;
        self.sum += if mark { x } else { -x };
        match self.k {
            0 if mark => self.k = 7, // not a start bit: a glitch, and no character lost
            6 => {
                self.k = 7;
                if mark && self.sum >= self.need {
                    self.good(out);
                } else {
                    (self.locked, self.held) = (false, NONE);
                }
            }
            k => {
                if k > 0 {
                    self.code |= (mark as u8) << (k - 1);
                }
                self.k = k + 1;
            }
        }
    }

    fn good(&mut self, out: &mut dyn FnMut(u8)) {
        let c = self.code;
        if self.locked {
            self.print(c, out);
        } else if self.held == NONE {
            self.held = c;
        } else {
            let first = core::mem::replace(&mut self.held, NONE);
            self.locked = true;
            self.figs = false;
            self.print(first, out);
            self.print(c, out);
        }
    }

    fn print(&mut self, c: u8, out: &mut dyn FnMut(u8)) {
        match c {
            FIGS_CODE => self.figs = true,
            LTRS_CODE => self.figs = false,
            _ => {
                let ch = if self.figs { FIGS } else { LTRS }[c as usize & 31];
                if ch == b' ' && self.usos {
                    self.figs = false; // unshift on space
                }
                if ch != 0 {
                    out(ch);
                }
            }
        }
    }
}
