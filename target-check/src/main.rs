//! Firmware-shaped build of a generated flowgraph for the RT-950 Pro's
//! AT32F403A (thumbv7em-none-eabihf). It links against Ferrite's application
//! memory map (link.x), so the linker itself enforces flash and RAM limits,
//! and grc2rs reads the section sizes from the ELF. It is not a bootable
//! image: there is no clock, DMA or .data/.bss start-up code.
#![no_std]
#![no_main]

#[allow(dead_code)]
mod flowgraph {
    include!("generated.rs");
}

use core::cell::UnsafeCell;
use flowgraph::{Flowgraph, FRAME_IN, FRAME_OUT};

struct Slot<T>(UnsafeCell<T>);
// Safety: single-threaded image; only `reset` touches these.
unsafe impl<T> Sync for Slot<T> {}

static FG: Slot<Flowgraph> = Slot(UnsafeCell::new(Flowgraph::new()));
static IN: Slot<[f32; FRAME_IN]> = Slot(UnsafeCell::new([0.0; FRAME_IN]));
#[cfg(text_sink)]
static TEXT: Slot<u8> = Slot(UnsafeCell::new(0));
static OUT: Slot<[f32; FRAME_OUT]> = Slot(UnsafeCell::new([0.0; FRAME_OUT]));

/// Stand-in for the DSP task: run one frame per loop. Volatile access keeps
/// the optimiser from deleting the flowgraph.
#[no_mangle]
pub unsafe extern "C" fn reset() -> ! {
    loop {
        let inp = core::ptr::read_volatile(IN.0.get());
        let out = &mut *OUT.0.get();
        #[cfg(not(text_sink))]
        (*FG.0.get()).process(&inp, out);
        #[cfg(text_sink)]
        (*FG.0.get()).process(&inp, &mut |c| core::ptr::write_volatile(TEXT.0.get(), c));
        core::ptr::write_volatile(OUT.0.get(), *out);
    }
}

#[link_section = ".vector_table.reset"]
#[used]
static RESET_VECTOR: unsafe extern "C" fn() -> ! = reset;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}
