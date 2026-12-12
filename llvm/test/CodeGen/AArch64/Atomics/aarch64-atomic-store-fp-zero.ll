; RUN: llc < %s -mtriple=aarch64 -global-isel=0 -O1 -verify-machineinstrs | FileCheck %s
; RUN: llc < %s -mtriple=aarch64 -mattr=+rcpc3 -global-isel=0 -O1 -verify-machineinstrs | FileCheck %s

; Positive FP zero has the same bit pattern as integer zero. Use the zero
; register even when the target supports direct FP stores for the ordering.

define void @store_zero_half(ptr %ptr) {
; CHECK-LABEL: store_zero_half:
; CHECK:       strh wzr, [x0]
; CHECK-NEXT:  strh wzr, [x0]
; CHECK-NEXT:  stlrh wzr, [x0]
; CHECK-NEXT:  stlrh wzr, [x0]
; CHECK-NEXT:  ret
  store atomic half 0.0, ptr %ptr unordered, align 2
  store atomic half 0.0, ptr %ptr monotonic, align 2
  store atomic half 0.0, ptr %ptr release, align 2
  store atomic half 0.0, ptr %ptr seq_cst, align 2
  ret void
}

define void @store_zero_bfloat(ptr %ptr) {
; CHECK-LABEL: store_zero_bfloat:
; CHECK:       strh wzr, [x0]
; CHECK-NEXT:  strh wzr, [x0]
; CHECK-NEXT:  stlrh wzr, [x0]
; CHECK-NEXT:  stlrh wzr, [x0]
; CHECK-NEXT:  ret
  store atomic bfloat 0xR0000, ptr %ptr unordered, align 2
  store atomic bfloat 0xR0000, ptr %ptr monotonic, align 2
  store atomic bfloat 0xR0000, ptr %ptr release, align 2
  store atomic bfloat 0xR0000, ptr %ptr seq_cst, align 2
  ret void
}

define void @store_zero_float(ptr %ptr) {
; CHECK-LABEL: store_zero_float:
; CHECK:       str wzr, [x0]
; CHECK-NEXT:  str wzr, [x0]
; CHECK-NEXT:  stlr wzr, [x0]
; CHECK-NEXT:  stlr wzr, [x0]
; CHECK-NEXT:  ret
  store atomic float 0.0, ptr %ptr unordered, align 4
  store atomic float 0.0, ptr %ptr monotonic, align 4
  store atomic float 0.0, ptr %ptr release, align 4
  store atomic float 0.0, ptr %ptr seq_cst, align 4
  ret void
}

define void @store_zero_double(ptr %ptr) {
; CHECK-LABEL: store_zero_double:
; CHECK:       str xzr, [x0]
; CHECK-NEXT:  str xzr, [x0]
; CHECK-NEXT:  stlr xzr, [x0]
; CHECK-NEXT:  stlr xzr, [x0]
; CHECK-NEXT:  ret
  store atomic double 0.0, ptr %ptr unordered, align 8
  store atomic double 0.0, ptr %ptr monotonic, align 8
  store atomic double 0.0, ptr %ptr release, align 8
  store atomic double 0.0, ptr %ptr seq_cst, align 8
  ret void
}
