; RUN: opt -S -mtriple=x86_64 -mattr=+sse2 < %s | FileCheck %s --check-prefixes=CHECK,SSE2,UNUSED
; RUN: opt -S -mtriple=x86_64 -mattr=+avx2 < %s | FileCheck %s --check-prefixes=CHECK,AVX2

define void @test() {
  ret void
}
