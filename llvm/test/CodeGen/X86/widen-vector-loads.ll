; RUN: llc < %s -mtriple=x86_64-- -mcpu=x86-64-v3 -verify-machineinstrs | FileCheck %s

; The loaded vector is smaller than the type used by the target legalizer.
define <2 x i32> @widen_vector_load_v2i32(ptr %p) {
; CHECK-LABEL: widen_vector_load_v2i32:
; CHECK:       vmovsd (%rdi), %xmm0
; CHECK-NEXT:  retq
  %v = load <2 x i32>, ptr %p, align 64
  ret <2 x i32> %v
}
