/* Ferrite's RT-950 Pro application map (firmware/memory.x in FerriteFW/ferrite):
   app flash starts after the 12 KB bootloader; 96 KB of SRAM. Note: the
   AT32F403A only runs code at zero wait states from the first 256 KB. */
MEMORY
{
  FLASH : ORIGIN = 0x08003000, LENGTH = 1012K
  RAM   : ORIGIN = 0x20000000, LENGTH = 96K
}

ENTRY(reset);

SECTIONS
{
  .vector_table ORIGIN(FLASH) :
  {
    LONG(ORIGIN(RAM) + LENGTH(RAM));
    KEEP(*(.vector_table.reset));
  } > FLASH

  .text : { *(.text .text.*); } > FLASH
  .rodata : ALIGN(4) { *(.rodata .rodata.*); } > FLASH
  .data : ALIGN(4) { *(.data .data.*); } > RAM AT > FLASH
  .bss (NOLOAD) : ALIGN(4) { *(.bss .bss.*); *(COMMON); } > RAM

  /DISCARD/ : { *(.ARM.exidx .ARM.exidx.*); *(.ARM.extab.*); }
}
