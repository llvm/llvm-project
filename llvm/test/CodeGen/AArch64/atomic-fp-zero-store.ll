; RUN: llc -mtriple=aarch64 -global-isel=0 -mattr=+rcpc3,+fullfp16,+bf16 -start-after=atomic-expand -verify-machineinstrs < %s | FileCheck %s
;
; Start after atomic-expand so the selector sees FP stores, as it would for
; zeros exposed by DAG combining rather than by IR constant folding.

define void @zero_f16(ptr %p) {
; CHECK-LABEL: zero_f16:
; CHECK:       strh wzr, [x0]
; CHECK-NEXT:  strh wzr, [x0]
; CHECK-NEXT:  stlrh wzr, [x0]
; CHECK-NEXT:  stlrh wzr, [x0]
  store atomic half 0.0, ptr %p unordered, align 2
  store atomic half 0.0, ptr %p monotonic, align 2
  store atomic half 0.0, ptr %p release, align 2
  store atomic half 0.0, ptr %p seq_cst, align 2
  ret void
}

define void @zero_bf16(ptr %p) {
; CHECK-LABEL: zero_bf16:
; CHECK:       strh wzr, [x0]
; CHECK-NEXT:  strh wzr, [x0]
; CHECK-NEXT:  stlrh wzr, [x0]
; CHECK-NEXT:  stlrh wzr, [x0]
  store atomic bfloat 0xR0000, ptr %p unordered, align 2
  store atomic bfloat 0xR0000, ptr %p monotonic, align 2
  store atomic bfloat 0xR0000, ptr %p release, align 2
  store atomic bfloat 0xR0000, ptr %p seq_cst, align 2
  ret void
}

define void @zero_f32(ptr %p) {
; CHECK-LABEL: zero_f32:
; CHECK:       str wzr, [x0]
; CHECK-NEXT:  str wzr, [x0]
; CHECK-NEXT:  stlr wzr, [x0]
; CHECK-NEXT:  stlr wzr, [x0]
  store atomic float 0.0, ptr %p unordered, align 4
  store atomic float 0.0, ptr %p monotonic, align 4
  store atomic float 0.0, ptr %p release, align 4
  store atomic float 0.0, ptr %p seq_cst, align 4
  ret void
}

define void @zero_f64(ptr %p) {
; CHECK-LABEL: zero_f64:
; CHECK:       str xzr, [x0]
; CHECK-NEXT:  str xzr, [x0]
; CHECK-NEXT:  stlr xzr, [x0]
; CHECK-NEXT:  stlr xzr, [x0]
  store atomic double 0.0, ptr %p unordered, align 8
  store atomic double 0.0, ptr %p monotonic, align 8
  store atomic double 0.0, ptr %p release, align 8
  store atomic double 0.0, ptr %p seq_cst, align 8
  ret void
}

define void @late_zero(ptr %p) {
; CHECK-LABEL: late_zero:
; CHECK:       stlr wzr, [x0]
  %v = call <2 x float> @llvm.aarch64.neon.fmax.v2f32(<2 x float> zeroinitializer, <2 x float> zeroinitializer)
  %lane = extractelement <2 x float> %v, i64 0
  store atomic float %lane, ptr %p release, align 4
  ret void
}

declare <2 x float> @llvm.aarch64.neon.fmax.v2f32(<2 x float>, <2 x float>)

define void @zero_offsets(ptr %p, i64 %idx) {
; CHECK-LABEL: zero_offsets:
; CHECK:       str wzr, [x0, #12]
; CHECK-NEXT:  stur wzr, [x0, #-4]
; CHECK-NEXT:  str wzr, [x0, x1, lsl #2]
; CHECK-NEXT:  stlur wzr, [x0, #-4]
  %scaled = getelementptr float, ptr %p, i64 3
  %unscaled = getelementptr float, ptr %p, i64 -1
  %indexed = getelementptr float, ptr %p, i64 %idx
  store atomic float 0.0, ptr %scaled monotonic, align 4
  store atomic float 0.0, ptr %unscaled monotonic, align 4
  store atomic float 0.0, ptr %indexed monotonic, align 4
  store atomic float 0.0, ptr %unscaled release, align 4
  ret void
}

define void @negative_zero(ptr %p) {
; CHECK-LABEL: negative_zero:
; CHECK-NOT:   stlr{{.*}} wzr
; CHECK:       ret
  store atomic float -0.0, ptr %p release, align 4
  ret void
}
