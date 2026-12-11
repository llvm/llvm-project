; MIPS I and MIPS II have no Status.FR bit, so only 32-bit FPRs, and FPXX
; code needs ldc1 and sdc1, which MIPS I lacks.

; RUN: not llc -mtriple=mips -mcpu=mips1 -mattr=+fp64 < %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=FP64
; RUN: not llc -mtriple=mipsel -mcpu=mips2 -mattr=+fp64 < %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=FP64
; RUN: not llc -mtriple=mips -mcpu=mips1 -mattr=+fpxx < %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=FPXX
; RUN: llc -mtriple=mips -mcpu=mips2 -mattr=+fpxx < %s | FileCheck %s
; RUN: llc -mtriple=mips64 -mcpu=mips3 -target-abi=o32 -mattr=+fp64 < %s \
; RUN:   | FileCheck %s

; FP64: LLVM ERROR: FPU with 64-bit registers is not available on MIPS I or MIPS II. Use -mcpu=mips3 or greater.
; FPXX: LLVM ERROR: FPXX is not available on MIPS I. Use -mcpu=mips2 or greater.

; CHECK-LABEL: f:
define double @f(double %x) {
  %r = fadd double %x, %x
  ret double %r
}
