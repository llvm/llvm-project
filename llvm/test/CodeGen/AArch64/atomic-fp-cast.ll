; RUN: opt -mtriple=aarch64 -S -passes='require<libcall-lowering-info>,atomic-expand' %s | FileCheck %s --check-prefixes=FP,NO-RCPC3,ALL
; RUN: opt -mtriple=aarch64 -mattr=+rcpc3 -S -passes='require<libcall-lowering-info>,atomic-expand' %s | FileCheck %s --check-prefixes=FP,RCPC3,ALL
; RUN: opt -mtriple=aarch64 -mattr=-fp-armv8 -S -passes='require<libcall-lowering-info>,atomic-expand' %s | FileCheck %s --check-prefixes=NOFP,ALL

define half @load_unordered_half(ptr %ptr) {
; FP-LABEL: define half @load_unordered_half(
; FP-NEXT:    [[VAL:%.*]] = load atomic half, ptr [[PTR:%.*]] unordered, align 2
; FP-NEXT:    ret half [[VAL]]
; NOFP-LABEL: define half @load_unordered_half(
; NOFP-NEXT:    [[INTVAL:%.*]] = load atomic i16, ptr [[PTR:%.*]] unordered, align 2
; NOFP-NEXT:    [[VAL:%.*]] = bitcast i16 [[INTVAL]] to half
; NOFP-NEXT:    ret half [[VAL]]
  %val = load atomic half, ptr %ptr unordered, align 2
  ret half %val
}

define bfloat @load_monotonic_bfloat(ptr %ptr) {
; FP-LABEL: define bfloat @load_monotonic_bfloat(
; FP-NEXT:    [[VAL:%.*]] = load atomic bfloat, ptr [[PTR:%.*]] monotonic, align 2
; FP-NEXT:    ret bfloat [[VAL]]
; NOFP-LABEL: define bfloat @load_monotonic_bfloat(
; NOFP-NEXT:    [[INTVAL:%.*]] = load atomic i16, ptr [[PTR:%.*]] monotonic, align 2
; NOFP-NEXT:    [[VAL:%.*]] = bitcast i16 [[INTVAL]] to bfloat
; NOFP-NEXT:    ret bfloat [[VAL]]
  %val = load atomic bfloat, ptr %ptr monotonic, align 2
  ret bfloat %val
}

define float @load_acquire_float(ptr %ptr) {
; NO-RCPC3-LABEL: define float @load_acquire_float(
; NO-RCPC3-NEXT:    [[INTVAL:%.*]] = load atomic i32, ptr [[PTR:%.*]] acquire, align 4
; NO-RCPC3-NEXT:    [[VAL:%.*]] = bitcast i32 [[INTVAL]] to float
; NO-RCPC3-NEXT:    ret float [[VAL]]
; RCPC3-LABEL: define float @load_acquire_float(
; RCPC3-NEXT:    [[VAL:%.*]] = load atomic float, ptr [[PTR:%.*]] acquire, align 4
; RCPC3-NEXT:    ret float [[VAL]]
; NOFP-LABEL: define float @load_acquire_float(
; NOFP-NEXT:    [[INTVAL:%.*]] = load atomic i32, ptr [[PTR:%.*]] acquire, align 4
; NOFP-NEXT:    [[VAL:%.*]] = bitcast i32 [[INTVAL]] to float
; NOFP-NEXT:    ret float [[VAL]]
  %val = load atomic float, ptr %ptr acquire, align 4
  ret float %val
}

define double @load_seq_cst_double(ptr %ptr) {
; ALL-LABEL: define double @load_seq_cst_double(
; ALL-NEXT:    [[INTVAL:%.*]] = load atomic i64, ptr [[PTR:%.*]] seq_cst, align 8
; ALL-NEXT:    [[VAL:%.*]] = bitcast i64 [[INTVAL]] to double
; ALL-NEXT:    ret double [[VAL]]
  %val = load atomic double, ptr %ptr seq_cst, align 8
  ret double %val
}

define void @store_unordered_half(ptr %ptr, half %val) {
; FP-LABEL: define void @store_unordered_half(
; FP-NEXT:    store atomic half [[VAL:%.*]], ptr [[PTR:%.*]] unordered, align 2
; FP-NEXT:    ret void
; NOFP-LABEL: define void @store_unordered_half(
; NOFP-NEXT:    [[INTVAL:%.*]] = bitcast half [[VAL:%.*]] to i16
; NOFP-NEXT:    store atomic i16 [[INTVAL]], ptr [[PTR:%.*]] unordered, align 2
; NOFP-NEXT:    ret void
  store atomic half %val, ptr %ptr unordered, align 2
  ret void
}

define void @store_monotonic_bfloat(ptr %ptr, bfloat %val) {
; FP-LABEL: define void @store_monotonic_bfloat(
; FP-NEXT:    store atomic bfloat [[VAL:%.*]], ptr [[PTR:%.*]] monotonic, align 2
; FP-NEXT:    ret void
; NOFP-LABEL: define void @store_monotonic_bfloat(
; NOFP-NEXT:    [[INTVAL:%.*]] = bitcast bfloat [[VAL:%.*]] to i16
; NOFP-NEXT:    store atomic i16 [[INTVAL]], ptr [[PTR:%.*]] monotonic, align 2
; NOFP-NEXT:    ret void
  store atomic bfloat %val, ptr %ptr monotonic, align 2
  ret void
}

define void @store_release_float(ptr %ptr, float %val) {
; NO-RCPC3-LABEL: define void @store_release_float(
; NO-RCPC3-NEXT:    [[INTVAL:%.*]] = bitcast float [[VAL:%.*]] to i32
; NO-RCPC3-NEXT:    store atomic i32 [[INTVAL]], ptr [[PTR:%.*]] release, align 4
; NO-RCPC3-NEXT:    ret void
; RCPC3-LABEL: define void @store_release_float(
; RCPC3-NEXT:    store atomic float [[VAL:%.*]], ptr [[PTR:%.*]] release, align 4
; RCPC3-NEXT:    ret void
; NOFP-LABEL: define void @store_release_float(
; NOFP-NEXT:    [[INTVAL:%.*]] = bitcast float [[VAL:%.*]] to i32
; NOFP-NEXT:    store atomic i32 [[INTVAL]], ptr [[PTR:%.*]] release, align 4
; NOFP-NEXT:    ret void
  store atomic float %val, ptr %ptr release, align 4
  ret void
}

define void @store_seq_cst_double(ptr %ptr, double %val) {
; NO-RCPC3-LABEL: define void @store_seq_cst_double(
; NO-RCPC3-NEXT:    [[INTVAL:%.*]] = bitcast double [[VAL:%.*]] to i64
; NO-RCPC3-NEXT:    store atomic i64 [[INTVAL]], ptr [[PTR:%.*]] seq_cst, align 8
; NO-RCPC3-NEXT:    ret void
; RCPC3-LABEL: define void @store_seq_cst_double(
; RCPC3-NEXT:    store atomic double [[VAL:%.*]], ptr [[PTR:%.*]] seq_cst, align 8
; RCPC3-NEXT:    ret void
; NOFP-LABEL: define void @store_seq_cst_double(
; NOFP-NEXT:    [[INTVAL:%.*]] = bitcast double [[VAL:%.*]] to i64
; NOFP-NEXT:    store atomic i64 [[INTVAL]], ptr [[PTR:%.*]] seq_cst, align 8
; NOFP-NEXT:    ret void
  store atomic double %val, ptr %ptr seq_cst, align 8
  ret void
}

; Cast to integer for atomic store of compile-time zero constant results in
; better codegen because of a dedicated zero register in GPR bank.
define void @store_monotonic_poszero_float(ptr %ptr) {
; ALL-LABEL: define void @store_monotonic_poszero_float(
; ALL-NEXT:    store atomic i32 0, ptr %ptr monotonic, align 4
  store atomic float 0.0, ptr %ptr monotonic, align 4
  ret void
}

define void @store_monotonic_negzero_float(ptr %ptr) {
; FP-LABEL: define void @store_monotonic_negzero_float(
; FP-NEXT:    store atomic float -0.000000e+00, ptr %ptr monotonic, align 4
; NOFP-LABEL: define void @store_monotonic_negzero_float(
; NOFP-NEXT:    store atomic i32 -2147483648, ptr %ptr monotonic, align 4
  store atomic float -0.0, ptr %ptr monotonic, align 4
  ret void
}

define void @store_seq_cst_poszero_double(ptr %ptr) {
; ALL-LABEL: define void @store_seq_cst_poszero_double(
; ALL-NEXT:    store atomic i64 0, ptr %ptr seq_cst, align 8
  store atomic double 0.0, ptr %ptr seq_cst, align 8
  ret void
}
