; REQUIRES: asserts
; RUN: llc < %s -mtriple=x86_64-- -debug-only=isel -o /dev/null 2>&1 | FileCheck %s

; A negative VECTOR_SHUFFLE mask index is UNDEF, not POISON. Inserting an undef
; element/subvector into a lane of a shuffle that is itself undef can't make
; the result more poisonous, so the insertion should be folded away when the
; DAG is built.

declare <4 x i32> @llvm.vector.insert.v4i32.v2i32(<4 x i32>, <2 x i32>, i64)

define <4 x i32> @insert_undef_elt_into_shuffle_undef_lane(<4 x i32> %a, <4 x i32> %b) {
; CHECK-LABEL: Initial selection DAG: %bb.0 'insert_undef_elt_into_shuffle_undef_lane:'
; CHECK:         vector_shuffle<0,u,2,7>
; CHECK-NOT:     insert_vector_elt
  %s = shufflevector <4 x i32> %a, <4 x i32> %b, <4 x i32> <i32 0, i32 poison, i32 2, i32 7>
  %r = insertelement <4 x i32> %s, i32 undef, i32 1
  ret <4 x i32> %r
}

define <4 x i32> @insert_undef_subvec_into_shuffle_undef_lane(<4 x i32> %a, <4 x i32> %b) {
; CHECK-LABEL: Initial selection DAG: %bb.0 'insert_undef_subvec_into_shuffle_undef_lane:'
; CHECK:         vector_shuffle<0,u,2,7>
; CHECK-NOT:     insert_subvector
  %s = shufflevector <4 x i32> %a, <4 x i32> %b, <4 x i32> <i32 0, i32 poison, i32 2, i32 7>
  %r = call <4 x i32> @llvm.vector.insert.v4i32.v2i32(<4 x i32> %s, <2 x i32> undef, i64 0)
  ret <4 x i32> %r
}
