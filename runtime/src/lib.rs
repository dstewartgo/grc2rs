//! Runtime blocks for flowgraphs compiled from GNU Radio Companion files by `grc2rs`.
//!
//! Design rules, chosen for a Cortex-M4F with ~100 KB of RAM:
//! * `no_std`, no heap. Every block is a plain struct with `const fn new`, so a
//!   whole flowgraph can live in a `static`.
//! * Filter taps are `&'static` arrays computed at compile time by `grc2rs`.
//! * Each `work` call processes one fixed-size frame. Frame sizes are chosen by
//!   the compiler so every block sees a whole number of samples per frame.
//! * Behaviour matches GNU Radio 3.10 sample for sample (to float rounding),
//!   except where a block's doc comment says otherwise.
#![no_std]

pub mod blocks;
pub mod cw;
pub mod plugin;
pub mod psk;
pub mod text;

pub use blocks::*;
pub use cw::*;
pub use psk::*;
pub use text::*;
