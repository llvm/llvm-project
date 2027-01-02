; RUN: llc < %s -filetype=obj
; RUN: llc < %s -filetype=asm

; Module-level asm assigning to the name of an ifunc, combined with an alias
; from that assigned name back to the ifunc, used to crash the ELF object
; writer on ARM: ARMELFStreamer::emitSymbolAttribute eagerly resolved the
; fragment of the ifunc symbol while the module-asm/ifunc assignment cycle
; was still being constructed, caching a bogus absolute fragment for the
; alias. The ELF writer then saw an "absolute" symbol whose base symbol
; still resolved to a defined symbol, breaking the pass-1/pass-2 invariant
; and reading SectionTable[-1].

target triple = "armv7-unknown-linux-gnueabihf"

module asm "memcpy = __GI_memcpy"

@__GI_memcpy = hidden alias ptr (ptr, ptr, i32), ptr @memcpy
@memcpy = ifunc ptr (ptr, ptr, i32), ptr @memcpy_ifunc

define internal ptr @memcpy_ifunc(i32 noundef %0) {
  ret ptr @sel
}

declare hidden ptr @sel(ptr noundef, ptr noundef, i32 noundef)
