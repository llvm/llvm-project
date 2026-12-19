; RUN: llc < %s -mtriple=i686-unknown-unknown -mattr=+sse,-sse2 | FileCheck %s --check-prefix=SSE1
; RUN: llc < %s -mtriple=x86_64-unknown-unknown -mattr=+sse2 | FileCheck %s --check-prefix=SSE2
; RUN: llc < %s -mtriple=x86_64-unknown-unknown -mattr=+avx512f | FileCheck %s --check-prefix=AVX512

define <4 x i32> @sse1_v4(<4 x float> %x) {
; SSE1-LABEL: sse1_v4:
; SSE1-NOT: cvtps2dq
; SSE1: cvtss2si
; SSE1: cvtss2si
; SSE1: retl
;
; SSE2-LABEL: sse1_v4:
; SSE2: cvtps2dq
; SSE2: retq
  %r = call <4 x i32> @llvm.x86.cvtss2si.v4i32(<4 x float> %x)
  ret <4 x i32> %r
}

define <5 x i32> @odd_v5(<5 x float> %x) {
; SSE1-LABEL: odd_v5:
; SSE1: cvtss2si
; SSE1: retl
;
; SSE2-LABEL: odd_v5:
; SSE2: cvtps2dq
; SSE2: retq
  %r = call <5 x i32> @llvm.x86.cvtss2si.v5i32(<5 x float> %x)
  ret <5 x i32> %r
}

define <2 x i32> @widen_v2(<2 x float> %x) {
; SSE1-LABEL: widen_v2:
; SSE1: cvtss2si
; SSE1: retl
;
; SSE2-LABEL: widen_v2:
; SSE2: cvtps2dq
; SSE2-NOT: cvtss2si
; SSE2: retq
  %r = call <2 x i32> @llvm.x86.cvtss2si.v2i32(<2 x float> %x)
  ret <2 x i32> %r
}

define <1 x i32> @v1(<1 x float> %x) {
; SSE1-LABEL: v1:
; SSE1: cvtss2si
; SSE1-NOT: cvtps2dq
; SSE1: retl
;
; AVX512-LABEL: v1:
; AVX512: vcvtss2si
; AVX512: retq
  %r = call <1 x i32> @llvm.x86.cvtss2si.v1i32(<1 x float> %x)
  ret <1 x i32> %r
}

define <8 x i32> @v8(<8 x float> %x) {
; SSE1-LABEL: v8:
; SSE1: cvtss2si
; SSE1-NOT: cvtps2dq
; SSE1: retl
;
; AVX512-LABEL: v8:
; AVX512: vcvtps2dq
; AVX512: retq
  %r = call <8 x i32> @llvm.x86.cvtss2si.v8i32(<8 x float> %x)
  ret <8 x i32> %r
}

define <16 x i32> @v16(<16 x float> %x) {
; SSE1-LABEL: v16:
; SSE1: cvtss2si
; SSE1-NOT: cvtps2dq
; SSE1: retl
;
; AVX512-LABEL: v16:
; AVX512: vcvtps2dq
; AVX512: retq
  %r = call <16 x i32> @llvm.x86.cvtss2si.v16i32(<16 x float> %x)
  ret <16 x i32> %r
}

define <32 x i32> @v32(<32 x float> %x) {
; SSE1-LABEL: v32:
; SSE1: cvtss2si
; SSE1-NOT: cvtps2dq
; SSE1: retl
;
; AVX512-LABEL: v32:
; AVX512: vcvtps2dq
; AVX512: retq
  %r = call <32 x i32> @llvm.x86.cvtss2si.v32i32(<32 x float> %x)
  ret <32 x i32> %r
}

declare <4 x i32> @llvm.x86.cvtss2si.v4i32(<4 x float>)
declare <5 x i32> @llvm.x86.cvtss2si.v5i32(<5 x float>)
declare <2 x i32> @llvm.x86.cvtss2si.v2i32(<2 x float>)
declare <1 x i32> @llvm.x86.cvtss2si.v1i32(<1 x float>)
declare <8 x i32> @llvm.x86.cvtss2si.v8i32(<8 x float>)
declare <16 x i32> @llvm.x86.cvtss2si.v16i32(<16 x float>)
declare <32 x i32> @llvm.x86.cvtss2si.v32i32(<32 x float>)
