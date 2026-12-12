; REQUIRES: zlib
; RUN: llc %s -filetype=obj -o - | llvm-objdump -s -j .llvm.odr - | FileCheck %s --check-prefix=ELF64
; RUN: llc -mtriple=i386-unknown-linux-gnu %s -filetype=obj -o - | llvm-objdump -s -j .llvm.odr - | FileCheck %s --check-prefix=ELF32

; Standard compression headers are target endian; the grouped body is 38 bytes.
; ELF64: 0000 01000000 00000000 26000000 00000000
; ELF64-NEXT: 0010 01000000 00000000 789c
; ELF32: 0000 01000000 26000000 01000000 789c

target triple = "x86_64-unknown-linux-gnu"

!llvm.odrtab = !{!0}
!0 = !{!"_ZTS1A", !"a.cc", i32 1, i32 7}
