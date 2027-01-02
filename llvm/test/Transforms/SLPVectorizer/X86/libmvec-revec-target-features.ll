; RUN: opt -passes=slp-vectorizer -slp-revec -vector-library=LIBMVEC -mattr=+avx -S %s | FileCheck %s --check-prefix=AVX
; RUN: opt -passes=slp-vectorizer -slp-revec -vector-library=LIBMVEC -mattr=+avx2 -S %s | FileCheck %s --check-prefix=AVX2

target triple = "x86_64-unknown-linux-gnu"

; The wider variant has no declaration and requires AVX2.
define void @widen_erf(ptr noalias %src, ptr noalias %dst) {
; AVX-LABEL: define void @widen_erf(
; AVX-COUNT-2: call <2 x double> @_ZGVbN2v_erf(
; AVX: ret void
; AVX2-LABEL: define void @widen_erf(
; AVX2: call <4 x double> @_ZGVdN4v_erf(
; AVX2: ret void
  %src1 = getelementptr <2 x double>, ptr %src, i64 1
  %dst1 = getelementptr <2 x double>, ptr %dst, i64 1
  %a = load <2 x double>, ptr %src
  %b = load <2 x double>, ptr %src1
  %x = call <2 x double> @_ZGVbN2v_erf(<2 x double> %a)
  %y = call <2 x double> @_ZGVbN2v_erf(<2 x double> %b)
  store <2 x double> %x, ptr %dst
  store <2 x double> %y, ptr %dst1
  ret void
}

declare <2 x double> @_ZGVbN2v_erf(<2 x double>) nounwind willreturn memory(none)
