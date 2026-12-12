//! As `main.rs`, for plugins: the loader and every block it can run, with the room for one flowgraph. What plugin
//! support costs the radio, whatever the plugins.
#![no_std]
#![no_main]

use core::cell::UnsafeCell;
use grrt::plugin::{Limits, Plugin};

struct Slot<T>(UnsafeCell<T>);
// Safety: single-threaded image; only `reset` touches these.
unsafe impl<T> Sync for Slot<T> {}

static PLUGIN: Slot<Plugin<256, 1408>> = Slot(UnsafeCell::new(Plugin::new()));
static IN: Slot<[f32; 384]> = Slot(UnsafeCell::new([0.0; 384]));
static TEXT: Slot<u8> = Slot(UnsafeCell::new(0));

/// Stand-ins for the SPI flash and the DSP task. Volatile access keeps the optimiser from deleting them.
#[no_mangle]
pub unsafe extern "C" fn reset() -> ! {
    let p = &mut *PLUGIN.0.get();
    let lim = Limits { rate_hz: 48_000, frame: 384, cycles: 480_000, samples: false };
    let r = p.load(&lim, &mut |at, b| {
        for (i, b) in b.iter_mut().enumerate() {
            *b = core::ptr::read_volatile((0x0801_0000 + at as usize + i) as *const u8);
        }
        true
    });
    core::ptr::write_volatile(TEXT.0.get(), r.is_ok() as u8);
    loop {
        let inp = &*core::hint::black_box(IN.0.get());
        p.process(inp, &mut |c| core::ptr::write_volatile(TEXT.0.get(), c));
    }
}

#[link_section = ".vector_table.reset"]
#[used]
static RESET_VECTOR: unsafe extern "C" fn() -> ! = reset;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}
