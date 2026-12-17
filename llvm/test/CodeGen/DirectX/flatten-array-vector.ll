; RUN: opt -S -passes=dxil-flatten-arrays -mtriple=dxil-pc-shadermodel6.9-library %s | FileCheck %s

target datalayout = "e-p:32:32-ve"

; CHECK: @vectors.1dim = internal global [6 x <3 x float>] zeroinitializer, align 4
@vectors = internal global [2 x [3 x <3 x float>]] zeroinitializer, align 4

; CHECK-LABEL: define <3 x float> @load_dynamic(
; CHECK: [[ROW:%.*]] = mul i32 %row, 3
; CHECK-NEXT: [[INDEX:%.*]] = add i32 2, [[ROW]]
; CHECK-NEXT: [[PTR:%.*]] = getelementptr [6 x <3 x float>], ptr @vectors.1dim, i32 0, i32 [[INDEX]]
; CHECK-NEXT: [[VALUE:%.*]] = load <3 x float>, ptr [[PTR]], align 4
; CHECK-NEXT: ret <3 x float> [[VALUE]]
define <3 x float> @load_dynamic(i32 %row) {
  %ptr = getelementptr [2 x [3 x <3 x float>]], ptr @vectors, i32 0, i32 %row, i32 2
  %value = load <3 x float>, ptr %ptr, align 4
  ret <3 x float> %value
}

; CHECK-LABEL: define void @store_constant(
; CHECK: [[ARRAY:%.*]] = alloca [6 x <3 x float>], align 4
; CHECK-NEXT: [[PTR:%.*]] = getelementptr [6 x <3 x float>], ptr [[ARRAY]], i32 0, i32 5
; CHECK-NEXT: store <3 x float> %value, ptr [[PTR]], align 4
define void @store_constant(<3 x float> %value) {
  %array = alloca [2 x [3 x <3 x float>]], align 4
  %ptr = getelementptr [2 x [3 x <3 x float>]], ptr %array, i32 0, i32 1, i32 2
  store <3 x float> %value, ptr %ptr, align 4
  ret void
}

; Byte offsets can be negative when indexing from an interior pointer.
; CHECK-LABEL: define <3 x float> @load_byte_offset(
; CHECK: [[BYTES:%.*]] = mul i32 %offset, 1
; CHECK-NEXT: [[ELEMENT:%.*]] = sdiv i32 [[BYTES]], 12
; CHECK-NEXT: [[INDEX:%.*]] = add i32 3, [[ELEMENT]]
; CHECK-NEXT: [[PTR:%.*]] = getelementptr [6 x <3 x float>], ptr @vectors.1dim, i32 0, i32 [[INDEX]]
; CHECK-NEXT: [[VALUE:%.*]] = load <3 x float>, ptr [[PTR]], align 4
; CHECK-NEXT: ret <3 x float> [[VALUE]]
define <3 x float> @load_byte_offset(i32 %index) {
  %row = getelementptr [2 x [3 x <3 x float>]], ptr @vectors, i32 0, i32 1
  %offset = mul i32 %index, 12
  %ptr = getelementptr i8, ptr %row, i32 %offset
  %value = load <3 x float>, ptr %ptr, align 4
  ret <3 x float> %value
}
