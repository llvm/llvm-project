; RUN: llc -mtriple=x86_64-linux-gnu -global-isel -global-isel-abort=1 -verify-machineinstrs -mattr=+ssse3 < %s | FileCheck %s --check-prefix=SSSE3
; RUN: llc -mtriple=x86_64-linux-gnu -global-isel -global-isel-abort=1 -verify-machineinstrs -mattr=+sse4.1 < %s | FileCheck %s --check-prefix=SSE41
; RUN: llc -mtriple=x86_64-linux-gnu -global-isel -global-isel-abort=1 -verify-machineinstrs -mattr=+avx2 < %s | FileCheck %s --check-prefix=AVX

define void @mul_bytes_8(ptr %out, ptr %a, ptr %b) {
; SSSE3-LABEL: mul_bytes_8:
; SSSE3-COUNT-2: punpcklbw
; SSSE3: pmullw
; SSSE3: pshufb
; SSE41-LABEL: mul_bytes_8:
; SSE41-DAG: pmovzxbw (%rsi),
; SSE41-DAG: pmovzxbw (%rdx),
; SSE41: pmullw
; SSE41-NEXT: pshufb
; SSE41-NEXT: movq
; AVX-LABEL: mul_bytes_8:
; AVX-DAG: vpmovzxbw (%rsi),
; AVX-DAG: vpmovzxbw (%rdx),
; AVX: vpmullw
; AVX-NEXT: vpshufb
  %x = load <8 x i8>, ptr %a, align 1
  %y = load <8 x i8>, ptr %b, align 1
  %z = mul <8 x i8> %x, %y
  store <8 x i8> %z, ptr %out, align 1
  ret void
}

define void @overwriting_store(ptr %out, ptr %a, ptr %b) {
; SSE41-LABEL: overwriting_store:
; SSE41: pmovzxbw (%rsi),
; SSE41: movq {{.*}}, (%rsi)
; SSE41: pmullw
  %x = load <8 x i8>, ptr %a, align 1
  %y = load <8 x i8>, ptr %b, align 1
  store <8 x i8> %y, ptr %a, align 1
  %z = mul <8 x i8> %x, %y
  store <8 x i8> %z, ptr %out, align 1
  ret void
}
