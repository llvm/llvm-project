; RUN: llc -irparser-canonicalize-geps=false -mtriple=dxil-pc-shadermodel6.8-library -O0 -stop-after=dxil-data-scalarization %s -o - | FileCheck %s --check-prefixes=CHECK,SCALAR
; RUN: llc -irparser-canonicalize-geps=false -mtriple=dxil-pc-shadermodel6.9-library -O0 -stop-before=dxil-flatten-arrays %s -o - | FileCheck %s --check-prefixes=CHECK,VECTOR

; Check that codegen scalarizes vector data only before SM 6.9.
; On SM 6.9 the pass is skipped, so stop before array flattening instead.

; SCALAR: @shared.scalarized = addrspace(3) global [2 x [3 x [4 x i32]]] zeroinitializer
; SCALAR: @static.scalarized = internal global [4 x i32] [i32 1, i32 2, i32 3, i32 4]
; VECTOR: @shared = addrspace(3) global [2 x [3 x <4 x i32>]] zeroinitializer
; VECTOR: @static = internal global <4 x i32> <i32 1, i32 2, i32 3, i32 4>
@shared = addrspace(3) global [2 x [3 x <4 x i32>]] zeroinitializer, align 4
@static = internal global <4 x i32> <i32 1, i32 2, i32 3, i32 4>, align 4

define void @vector_storage(i32 %index) {
; CHECK-LABEL: define void @vector_storage(
; SCALAR: alloca [4 x i32]
; SCALAR: getelementptr [2 x [3 x [4 x i32]]], ptr addrspace(3) @shared.scalarized
; SCALAR: getelementptr [4 x i32], ptr @static.scalarized, i32 0, i32 %index
; VECTOR: alloca <4 x i32>
; VECTOR: getelementptr [2 x [3 x <4 x i32>]], ptr addrspace(3) @shared
; VECTOR: getelementptr <4 x i32>, ptr @static, i32 0, i32 %index
  %slot = alloca <4 x i32>, align 4
  %ptr = getelementptr [2 x [3 x <4 x i32>]], ptr addrspace(3) @shared, i32 0, i32 1, i32 %index
  %component = getelementptr <4 x i32>, ptr @static, i32 0, i32 %index
  ret void
}

define i32 @dynamic_index(<4 x i32> %value, i32 %element, i32 %index) {
; CHECK-LABEL: define i32 @dynamic_index(
; SCALAR: alloca [4 x i32]
; SCALAR: store i32 %element
; VECTOR-NOT: alloca
; VECTOR: insertelement <4 x i32> %value, i32 %element, i32 %index
; VECTOR-NEXT: {{.*}}extractelement <4 x i32> {{.*}}, i32 %index
  %updated = insertelement <4 x i32> %value, i32 %element, i32 %index
  %result = extractelement <4 x i32> %updated, i32 %index
  ret i32 %result
}
