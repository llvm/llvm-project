; -fp64 (-mfp32 in Clang) selects 32-bit FPRs. It must not also turn off
; MIPS III and later, which used to imply 64-bit FPRs.

; RUN: llc -mtriple=mipsel -mcpu=mips3 -mattr=-fp64 -filetype=obj < %s \
; RUN:   | llvm-readobj -A - | FileCheck %s --check-prefix=MIPS3
; RUN: llc -mtriple=mipsel -mcpu=mips4 -mattr=-fp64 -filetype=obj < %s \
; RUN:   | llvm-readobj -A - | FileCheck %s --check-prefix=MIPS4
; RUN: llc -mtriple=mipsel -mcpu=mips64 -mattr=-fp64 -filetype=obj < %s \
; RUN:   | llvm-readobj -A - | FileCheck %s --check-prefix=MIPS64
; RUN: llc -mtriple=mipsel -mcpu=mips64r2 -mattr=-fp64 -filetype=obj < %s \
; RUN:   | llvm-readobj -A - | FileCheck %s --check-prefix=MIPS64R2
; RUN: llc -mtriple=mipsel -mcpu=mips3 -mattr=-fp64,+fp64 -filetype=obj < %s \
; RUN:   | llvm-readobj -A - | FileCheck %s --check-prefixes=MIPS3,FP64

; MIPS32r6 and MIPS64r6 have no 32-bit FPR mode.
; RUN: not llc -mtriple=mipsel -mcpu=mips32r6 -mattr=-fp64 < %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=R6
; RUN: not llc -mtriple=mips64el -mcpu=mips64r6 -mattr=-fp64 < %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=R6-64

; MIPS3:    ISA: MIPS3
; MIPS4:    ISA: MIPS4
; MIPS64:   ISA: MIPS64
; MIPS64R2: ISA: MIPS64r2
; FP64:     CPR1 size: 64
; R6:       LLVM ERROR: MIPS32r6 requires 64-bit FP registers
; R6-64:    LLVM ERROR: MIPS64r6 requires 64-bit FP registers

define double @f(double %x) {
  %r = fadd double %x, %x
  ret double %r
}
