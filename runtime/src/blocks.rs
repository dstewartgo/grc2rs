//! Float-stream blocks. Each mirrors a GNU Radio 3.10 block; the GRC block id
//! is given in each doc comment. Reference behaviour was measured against GNU
//! Radio 3.10.12 (see `grc2rs/tests/gr_probe_blocks.py`).

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

/// Dot product of two equal-length slices. Four accumulators let the compiler
/// keep the FPU pipeline busy on Cortex-M4F; the result differs from a single
/// running sum only by float rounding (GNU Radio's VOLK kernels reorder too).
#[inline(always)]
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut s = [0.0f32; 4];
    let chunks = n / 4;
    for c in 0..chunks {
        let i = c * 4;
        s[0] += a[i] * b[i];
        s[1] += a[i + 1] * b[i + 1];
        s[2] += a[i + 2] * b[i + 2];
        s[3] += a[i + 3] * b[i + 3];
    }
    let mut tail = 0.0f32;
    for i in chunks * 4..n {
        tail += a[i] * b[i];
    }
    (s[0] + s[1]) + (s[2] + s[3]) + tail
}

/// A ring of the last `N` samples, oldest first when read with `dot_rev`.
#[derive(Clone)]
pub struct History<const N: usize> {
    buf: [f32; N],
    /// Index of the oldest sample (= where the next sample is written).
    pos: usize,
}

impl<const N: usize> History<N> {
    pub const fn new() -> Self {
        Self { buf: [0.0; N], pos: 0 }
    }
    #[inline(always)]
    pub fn push(&mut self, x: f32) {
        self.buf[self.pos] = x;
        self.pos += 1;
        if self.pos == N {
            self.pos = 0;
        }
    }
    /// `sum_k taps[k] * x[n-k]`, given `rtaps` = taps reversed (oldest-first order).
    #[inline(always)]
    pub fn dot_rev(&self, rtaps: &[f32; N]) -> f32 {
        let split = N - self.pos;
        dot(&rtaps[..split], &self.buf[self.pos..]) + dot(&rtaps[split..], &self.buf[..self.pos])
    }
}

impl<const N: usize> Default for History<N> {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Arithmetic
// ---------------------------------------------------------------------------

/// `blocks_multiply_const_vxx` (float, vlen 1).
pub struct MultiplyConst {
    pub k: f32,
}
impl MultiplyConst {
    pub const fn new(k: f32) -> Self {
        Self { k }
    }
    pub fn work(&mut self, inp: &[f32], out: &mut [f32]) {
        for (o, &x) in out.iter_mut().zip(inp) {
            *o = x * self.k;
        }
    }
}

/// `blocks_add_const_vxx` (float, vlen 1).
pub struct AddConst {
    pub k: f32,
}
impl AddConst {
    pub const fn new(k: f32) -> Self {
        Self { k }
    }
    pub fn work(&mut self, inp: &[f32], out: &mut [f32]) {
        for (o, &x) in out.iter_mut().zip(inp) {
            *o = x + self.k;
        }
    }
}

/// `blocks_add_xx` (float).
pub struct Add;
impl Add {
    pub const fn new() -> Self {
        Self
    }
    pub fn work(&mut self, ins: &[&[f32]], out: &mut [f32]) {
        out.copy_from_slice(&ins[0][..out.len()]);
        for inp in &ins[1..] {
            for (o, &x) in out.iter_mut().zip(inp.iter()) {
                *o += x;
            }
        }
    }
}

/// `blocks_sub_xx` (float): `in0 - in1 - in2 ...`.
pub struct Sub;
impl Sub {
    pub const fn new() -> Self {
        Self
    }
    pub fn work(&mut self, ins: &[&[f32]], out: &mut [f32]) {
        out.copy_from_slice(&ins[0][..out.len()]);
        for inp in &ins[1..] {
            for (o, &x) in out.iter_mut().zip(inp.iter()) {
                *o -= x;
            }
        }
    }
}

/// `blocks_multiply_xx` (float).
pub struct Multiply;
impl Multiply {
    pub const fn new() -> Self {
        Self
    }
    pub fn work(&mut self, ins: &[&[f32]], out: &mut [f32]) {
        out.copy_from_slice(&ins[0][..out.len()]);
        for inp in &ins[1..] {
            for (o, &x) in out.iter_mut().zip(inp.iter()) {
                *o *= x;
            }
        }
    }
}

/// `blocks_divide_xx` (float).
pub struct Divide;
impl Divide {
    pub const fn new() -> Self {
        Self
    }
    pub fn work(&mut self, ins: &[&[f32]], out: &mut [f32]) {
        out.copy_from_slice(&ins[0][..out.len()]);
        for inp in &ins[1..] {
            for (o, &x) in out.iter_mut().zip(inp.iter()) {
                *o /= x;
            }
        }
    }
}

/// `blocks_abs_xx` (float).
pub struct Abs;
impl Abs {
    pub const fn new() -> Self {
        Self
    }
    pub fn work(&mut self, inp: &[f32], out: &mut [f32]) {
        for (o, &x) in out.iter_mut().zip(inp) {
            *o = libm::fabsf(x);
        }
    }
}

/// `blocks_threshold_ff`: hysteresis comparator producing 0.0 / 1.0.
pub struct Threshold {
    lo: f32,
    hi: f32,
    state: f32,
}
impl Threshold {
    pub const fn new(lo: f32, hi: f32, initial: f32) -> Self {
        Self { lo, hi, state: initial }
    }
    pub fn work(&mut self, inp: &[f32], out: &mut [f32]) {
        for (o, &x) in out.iter_mut().zip(inp) {
            if x > self.hi {
                self.state = 1.0;
            } else if x < self.lo {
                self.state = 0.0;
            }
            *o = self.state;
        }
    }
}

/// `blocks_delay` (float, one port): output = input delayed by `N` samples.
pub struct Delay<const N: usize> {
    ring: [f32; N],
    pos: usize,
}
impl<const N: usize> Delay<N> {
    pub const fn new() -> Self {
        Self { ring: [0.0; N], pos: 0 }
    }
    pub fn work(&mut self, inp: &[f32], out: &mut [f32]) {
        for (o, &x) in out.iter_mut().zip(inp) {
            *o = self.ring[self.pos];
            self.ring[self.pos] = x;
            self.pos += 1;
            if self.pos == N {
                self.pos = 0;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// FIR family
// ---------------------------------------------------------------------------

/// `fir_filter_xxx` (fff) and `low/high/band_pass/band_reject_filter`
/// (fir_filter_fff): `y[m] = sum_k h[k] x[m*DEC - k]`, zero initial history.
/// `rtaps` holds the taps reversed.
pub struct FirFilter<const NT: usize, const DEC: usize> {
    rtaps: &'static [f32; NT],
    hist: History<NT>,
    phase: usize,
}
impl<const NT: usize, const DEC: usize> FirFilter<NT, DEC> {
    pub const fn new(rtaps: &'static [f32; NT]) -> Self {
        Self { rtaps, hist: History::new(), phase: 0 }
    }
    pub fn work(&mut self, inp: &[f32], out: &mut [f32]) {
        let mut o = 0;
        for &x in inp {
            self.hist.push(x);
            if self.phase == 0 {
                out[o] = self.hist.dot_rev(self.rtaps);
                o += 1;
            }
            self.phase += 1;
            if self.phase == DEC {
                self.phase = 0;
            }
        }
        debug_assert_eq!(o, out.len());
    }
}

/// `interp_fir_filter_xxx` (fff) and the `interp_fir_filter_fff` variants of
/// the windowed filter blocks: `y[n*I + j] = sum_k h[j + k*I] x[n - k]`.
/// `branches[j]` holds polyphase branch `j`, reversed.
pub struct InterpFir<const NPB: usize, const I: usize> {
    branches: &'static [[f32; NPB]; I],
    hist: History<NPB>,
}
impl<const NPB: usize, const I: usize> InterpFir<NPB, I> {
    pub const fn new(branches: &'static [[f32; NPB]; I]) -> Self {
        Self { branches, hist: History::new() }
    }
    pub fn work(&mut self, inp: &[f32], out: &mut [f32]) {
        let mut o = 0;
        for &x in inp {
            self.hist.push(x);
            for b in self.branches.iter() {
                out[o] = self.hist.dot_rev(b);
                o += 1;
            }
        }
        debug_assert_eq!(o, out.len());
    }
}

/// `rational_resampler_xxx` (fff).
///
/// GNU Radio's resampler, unlike its FIR filters, does not zero-fill its
/// history: its first output already uses the first `NPB` input samples. To
/// keep fixed frame sizes we run GNU Radio's exact algorithm and queue its
/// output behind `K = floor((NPB-1)*I/D)` leading zeros. The output is
/// therefore GNU Radio's sequence delayed by exactly `K` samples.
/// `CAP` is the output queue capacity, sized by the compiler.
pub struct RationalResampler<const NPB: usize, const I: usize, const D: usize, const CAP: usize> {
    branches: &'static [[f32; NPB]; I],
    hist: History<NPB>,
    seen: usize,
    ctr: usize,
    q: [f32; CAP],
    q_head: usize,
    q_len: usize,
}
impl<const NPB: usize, const I: usize, const D: usize, const CAP: usize> RationalResampler<NPB, I, D, CAP> {
    pub const LEAD_ZEROS: usize = (NPB - 1) * I / D;

    pub const fn new(branches: &'static [[f32; NPB]; I]) -> Self {
        Self {
            branches,
            hist: History::new(),
            seen: 0,
            ctr: 0,
            q: [0.0; CAP],
            q_head: 0,
            q_len: Self::LEAD_ZEROS,
        }
    }
    #[inline(always)]
    fn enqueue(&mut self, y: f32) {
        let mut tail = self.q_head + self.q_len;
        if tail >= CAP {
            tail -= CAP;
        }
        self.q[tail] = y;
        self.q_len += 1;
        debug_assert!(self.q_len <= CAP);
    }
    pub fn work(&mut self, inp: &[f32], out: &mut [f32]) {
        for &x in inp {
            self.hist.push(x);
            if self.seen < NPB {
                self.seen += 1;
                if self.seen < NPB {
                    continue;
                }
            }
            while self.ctr < I {
                let y = self.hist.dot_rev(&self.branches[self.ctr]);
                self.enqueue(y);
                self.ctr += D;
            }
            self.ctr -= I;
        }
        debug_assert!(self.q_len >= out.len());
        for o in out.iter_mut() {
            *o = self.q[self.q_head];
            self.q_head += 1;
            if self.q_head == CAP {
                self.q_head = 0;
            }
            self.q_len -= 1;
        }
    }
}

// ---------------------------------------------------------------------------
// IIR family
// ---------------------------------------------------------------------------

/// `iir_filter_xxx` (ffd) and `analog_fm_deemph`.
/// `y[n] = sum_k ff[k] x[n-k] + sum_{k>=1} fb[k] y[n-k]`, double accumulator.
/// The compiler negates `fb` when the .grc has `oldstyle = False`.
/// Note: double precision is software-emulated on Cortex-M4F; keep these small.
pub struct Iir<const NFF: usize, const NFB: usize> {
    ff: &'static [f64; NFF],
    fb: &'static [f64; NFB],
    xh: [f32; NFF],
    yh: [f64; NFB],
    xp: usize,
    yp: usize,
}
impl<const NFF: usize, const NFB: usize> Iir<NFF, NFB> {
    pub const fn new(ff: &'static [f64; NFF], fb: &'static [f64; NFB]) -> Self {
        Self { ff, fb, xh: [0.0; NFF], yh: [0.0; NFB], xp: 0, yp: 0 }
    }
    pub fn work(&mut self, inp: &[f32], out: &mut [f32]) {
        for (o, &x) in out.iter_mut().zip(inp) {
            // xh/yh are rings; index p holds the newest entry after the write.
            self.xp = if self.xp == 0 { NFF - 1 } else { self.xp - 1 };
            self.xh[self.xp] = x;
            let mut acc = 0.0f64;
            let mut idx = self.xp;
            for k in 0..NFF {
                acc += self.ff[k] * self.xh[idx] as f64;
                idx += 1;
                if idx == NFF {
                    idx = 0;
                }
            }
            if NFB > 1 {
                // yh[yp] holds y[n-1], yh[yp+1] holds y[n-2], ...
                let mut idx = self.yp;
                for k in 1..NFB {
                    acc += self.fb[k] * self.yh[idx];
                    idx += 1;
                    if idx == NFB {
                        idx = 0;
                    }
                }
                self.yp = if self.yp == 0 { NFB - 1 } else { self.yp - 1 };
                self.yh[self.yp] = acc;
            }
            *o = acc as f32;
        }
    }
}

/// `single_pole_iir_filter_xx` (ff, vlen 1): `y = a*x + (1-a)*y[n-1]`.
pub struct SinglePoleIir {
    alpha: f64,
    one_minus_alpha: f64,
    prev: f32,
}
impl SinglePoleIir {
    pub const fn new(alpha: f64) -> Self {
        Self { alpha, one_minus_alpha: 1.0 - alpha, prev: 0.0 }
    }
    pub fn work(&mut self, inp: &[f32], out: &mut [f32]) {
        for (o, &x) in out.iter_mut().zip(inp) {
            let y = (self.alpha * x as f64 + self.one_minus_alpha * self.prev as f64) as f32;
            self.prev = y;
            *o = y;
        }
    }
}

/// Running sum of the last `N` samples with periodic exact recomputation, the
/// building block of moving averages and DC blockers.
struct RunningSum<const N: usize> {
    ring: [f32; N],
    pos: usize,
    sum: f32,
    since_recompute: usize,
}
impl<const N: usize> RunningSum<N> {
    const RECOMPUTE: usize = 4096;
    const fn new() -> Self {
        Self { ring: [0.0; N], pos: 0, sum: 0.0, since_recompute: 0 }
    }
    #[inline(always)]
    fn push(&mut self, x: f32) -> f32 {
        let old = self.ring[self.pos];
        self.ring[self.pos] = x;
        self.pos += 1;
        if self.pos == N {
            self.pos = 0;
        }
        self.since_recompute += 1;
        if self.since_recompute >= Self::RECOMPUTE {
            self.since_recompute = 0;
            self.sum = self.ring.iter().sum();
        } else {
            self.sum += x - old;
        }
        self.sum
    }
}

/// `blocks_moving_average_xx` (float, vlen 1): `y = scale * sum(last N inputs)`.
pub struct MovingAverage<const N: usize> {
    rs: RunningSum<N>,
    scale: f32,
}
impl<const N: usize> MovingAverage<N> {
    pub const fn new(scale: f32) -> Self {
        Self { rs: RunningSum::new(), scale }
    }
    pub fn work(&mut self, inp: &[f32], out: &mut [f32]) {
        for (o, &x) in out.iter_mut().zip(inp) {
            *o = self.rs.push(x) * self.scale;
        }
    }
}

/// `dc_blocker_xx` (ff). Short form: `x[n-(D-1)] - MA_D(MA_D(x))`.
/// Long form: `x[n-2(D-1)] - MA_D^4(x)`. `DL` is the delay length (D-1 or 2(D-1)).
pub struct DcBlocker<const D: usize, const DL: usize> {
    ma: [RunningSum<D>; 4],
    stages: usize,
    delay: [f32; DL],
    dpos: usize,
}
impl<const D: usize, const DL: usize> DcBlocker<D, DL> {
    pub const fn new(long_form: bool) -> Self {
        Self {
            ma: [RunningSum::new(), RunningSum::new(), RunningSum::new(), RunningSum::new()],
            stages: if long_form { 4 } else { 2 },
            delay: [0.0; DL],
            dpos: 0,
        }
    }
    pub fn work(&mut self, inp: &[f32], out: &mut [f32]) {
        let inv = 1.0 / D as f32;
        for (o, &x) in out.iter_mut().zip(inp) {
            let mut y = x;
            for s in 0..self.stages {
                y = self.ma[s].push(y) * inv;
            }
            let delayed = if DL == 0 {
                x
            } else {
                let d = self.delay[self.dpos];
                self.delay[self.dpos] = x;
                self.dpos += 1;
                if self.dpos == DL {
                    self.dpos = 0;
                }
                d
            };
            *o = delayed - y;
        }
    }
}

// ---------------------------------------------------------------------------
// Gain control
// ---------------------------------------------------------------------------

/// `analog_agc_xx` (float).
pub struct Agc {
    rate: f32,
    reference: f32,
    gain: f32,
    max_gain: f32,
}
impl Agc {
    pub const fn new(rate: f32, reference: f32, gain: f32, max_gain: f32) -> Self {
        Self { rate, reference, gain, max_gain }
    }
    pub fn work(&mut self, inp: &[f32], out: &mut [f32]) {
        for (o, &x) in out.iter_mut().zip(inp) {
            let y = x * self.gain;
            self.gain += self.rate * (self.reference - libm::fabsf(y));
            if self.max_gain > 0.0 && self.gain > self.max_gain {
                self.gain = self.max_gain;
            }
            *o = y;
        }
    }
}

// ---------------------------------------------------------------------------
// Sources
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Waveform {
    Const,
    Sin,
    Cos,
    Square,
    Triangle,
    Saw,
}

/// `analog_sig_source_x` (float). Phase is a 32-bit fixed-point accumulator,
/// as in GNU Radio (`i32::MIN` = -pi), so frequency never drifts.
pub struct SigSource {
    wave: Waveform,
    phase: i32,
    phase_inc: i32,
    ampl: f32,
    offset: f32,
}
impl SigSource {
    pub const fn new(wave: Waveform, phase: i32, phase_inc: i32, ampl: f32, offset: f32) -> Self {
        Self { wave, phase, phase_inc, ampl, offset }
    }
    pub fn work(&mut self, out: &mut [f32]) {
        const PI: f32 = core::f32::consts::PI;
        const SCALE: f32 = PI / 2_147_483_648.0;
        for o in out.iter_mut() {
            let p = self.phase as f32 * SCALE; // [-pi, pi)
            let v = match self.wave {
                Waveform::Const => self.ampl,
                Waveform::Sin => self.ampl * sin_phase(self.phase),
                Waveform::Cos => self.ampl * sin_phase(self.phase.wrapping_add(1 << 30)),
                Waveform::Square => {
                    if self.phase < 0 {
                        self.ampl
                    } else {
                        0.0
                    }
                }
                Waveform::Triangle => self.ampl * (1.0 - libm::fabsf(p) / PI),
                Waveform::Saw => self.ampl * (p / (2.0 * PI) + 0.5),
            };
            *o = v + self.offset;
            self.phase = self.phase.wrapping_add(self.phase_inc);
        }
    }
}

/// sin of a fixed-point phase (2^31 = pi), in single precision only: libm's `sinf` works in f64, which the
/// Cortex-M4F does in software (slow).
/// Folded to +-pi/2 in integers, exactly, then the Taylor series to x^11 (its next term is under 6e-8).
#[inline]
pub fn sin_phase(p: i32) -> f32 {
    const Q: i32 = 1 << 30;
    let p = if !(-Q..=Q).contains(&p) { i32::MIN.wrapping_sub(p) } else { p };
    let x = p as f32 * (core::f32::consts::PI / 2_147_483_648.0);
    let z = x * x;
    x + x * z * (-1.0 / 6.0 + z * (1.0 / 120.0 + z * (-1.0 / 5040.0 + z * (1.0 / 362_880.0 - z * (1.0 / 39_916_800.0)))))
}
