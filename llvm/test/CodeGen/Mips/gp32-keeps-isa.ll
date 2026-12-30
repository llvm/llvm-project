; -gp64 selects 32-bit GPRs. It must not also turn off MIPS III and later,
; which used to imply 64-bit GPRs.

; RUN: llc -mtriple=mipsel -mcpu=mips3 -mattr=-gp64 -filetype=obj < %s \
; RUN:   | llvm-readobj -A - | FileCheck %s --check-prefixes=MIPS3,GP32
; RUN: llc -mtriple=mipsel -mcpu=mips4 -mattr=-gp64 -filetype=obj < %s \
; RUN:   | llvm-readobj -A - | FileCheck %s --check-prefixes=MIPS4,GP32
; RUN: llc -mtriple=mipsel -mcpu=mips64 -mattr=-gp64 -filetype=obj < %s \
; RUN:   | llvm-readobj -A - | FileCheck %s --check-prefixes=MIPS64,GP32
; RUN: llc -mtriple=mipsel -mcpu=mips64r2 -mattr=-gp64 -filetype=obj < %s \
; RUN:   | llvm-readobj -A - | FileCheck %s --check-prefixes=MIPS64R2,GP32

; N64 still needs 64-bit GPRs.
; RUN: not llc -mtriple=mips64el -mcpu=mips3 -target-abi=n64 -mattr=-gp64 \
; RUN:   < %s 2>&1 | FileCheck %s --check-prefix=N64

; MIPS3:    ISA: MIPS3
; MIPS4:    ISA: MIPS4
; MIPS64:   ISA: MIPS64
; MIPS64R2: ISA: MIPS64r2
; GP32:     GPR size: 32
; N64:      LLVM ERROR: 64-bit code requested on a subtarget that doesn't support it!

define i32 @f(i32 %x) {
  %r = add i32 %x, %x
  ret i32 %r
}
