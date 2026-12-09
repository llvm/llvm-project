; RUN: opt -passes=vector-combine -S -mtriple=x86_64-unknown-linux-gnu -mattr=+sse2 < %s | FileCheck %s

; Combining two bytes into an i16 lane would poison the defined byte.
define noundef i8 @preserve_defined_byte() {
; CHECK-LABEL: define noundef i8 @preserve_defined_byte(
; CHECK:         [[RAW:%.*]] = load b32, ptr %p, align 1
; CHECK-NEXT:    [[VEC:%.*]] = insertelement <4 x b32> poison, b32 [[RAW]], i64 0
; CHECK-NEXT:    [[LANE:%.*]] = extractelement <4 x b32> [[VEC]], i64 0
; CHECK-NEXT:    [[B:%.*]] = bitextract i8, b32 [[LANE]], i32 0
; CHECK-NEXT:    ret i8 [[B]]
  %buf = alloca [16 x i8], align 16
  %p = getelementptr inbounds i8, ptr %buf, i64 2
  %bytes = bitinsert b32 poison, i8 42, i32 0
  store b32 %bytes, ptr %p, align 1
  %raw = load b32, ptr %p, align 1
  %ins = insertelement <4 x b32> poison, b32 %raw, i64 0
  %lane = extractelement <4 x b32> %ins, i64 0
  %defined = bitextract i8, b32 %lane, i32 0
  ret i8 %defined
}

define <4 x b32> @unaligned_byte_vector_extract(ptr align 16 dereferenceable(16) %base) {
; CHECK-LABEL: define <4 x b32> @unaligned_byte_vector_extract(
; CHECK:         [[PTR:%.*]] = getelementptr inbounds i8, ptr %base, i64 2
; CHECK-NEXT:    [[RAW:%.*]] = load b32, ptr [[PTR]], align 1
; CHECK-NEXT:    [[R:%.*]] = insertelement <4 x b32> poison, b32 [[RAW]], i64 0
; CHECK-NEXT:    ret <4 x b32> [[R]]
  %ptr = getelementptr inbounds i8, ptr %base, i64 2
  %loaded = load <2 x b32>, ptr %ptr, align 1
  %first = extractelement <2 x b32> %loaded, i64 0
  %result = insertelement <4 x b32> poison, b32 %first, i64 0
  ret <4 x b32> %result
}

; Widening with the original element type still preserves the byte lanes.
define <4 x b32> @element_aligned_byte_scalar(ptr align 16 dereferenceable(16) %base) {
; CHECK-LABEL: define <4 x b32> @element_aligned_byte_scalar(
; CHECK:         [[WIDE:%.*]] = load <2 x b32>, ptr %base, align 16
; CHECK-NEXT:    [[R:%.*]] = shufflevector <2 x b32> [[WIDE]], <2 x b32> poison, <4 x i32> <i32 1, i32 poison, i32 poison, i32 poison>
; CHECK-NEXT:    ret <4 x b32> [[R]]
  %ptr = getelementptr inbounds i8, ptr %base, i64 4
  %loaded = load b32, ptr %ptr, align 1
  %result = insertelement <4 x b32> poison, b32 %loaded, i64 0
  ret <4 x b32> %result
}
