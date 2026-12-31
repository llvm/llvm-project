; REQUIRES: asserts
; RUN: opt -mtriple=hexagon --enable-hexagon-scalar-vectorization \
; RUN:   -passes=vector-combine -S %s -o /dev/null
; RUN: opt -mtriple=hexagon --enable-hexagon-scalar-vectorization \
; RUN:   -passes='print<cost-model>' -disable-output %s 2>&1 | FileCheck %s

; VectorCombine and SLP can ask for the cost of a shuffle of pointers.  On the
; scalar-SIMD path it is priced as the same shuffle of pointer-sized integers
; instead of reaching MVT::getVT, which cannot represent a pointer vector.

; CHECK: Found an estimated cost of 0 for instruction:   %shuf = shufflevector <2 x ptr>
define <4 x ptr> @ptr_shuffle_no_crash(<2 x ptr> %in) {
entry:
  %shuf = shufflevector <2 x ptr> %in, <2 x ptr> poison,
                       <4 x i32> <i32 0, i32 1, i32 poison, i32 poison>
  ret <4 x ptr> %shuf
}

; CHECK: Found an estimated cost of 2 for instruction:   %shuf = shufflevector <4 x ptr>
define <4 x ptr> @ptr_reverse(<4 x ptr> %in) {
  %shuf = shufflevector <4 x ptr> %in, <4 x ptr> poison, <4 x i32> <i32 3, i32 2, i32 1, i32 0>
  ret <4 x ptr> %shuf
}

; CHECK: Found an estimated cost of 2 for instruction:   %shuf = shufflevector <4 x i32>
define <4 x i32> @int_reverse(<4 x i32> %in) {
  %shuf = shufflevector <4 x i32> %in, <4 x i32> poison, <4 x i32> <i32 3, i32 2, i32 1, i32 0>
  ret <4 x i32> %shuf
}
