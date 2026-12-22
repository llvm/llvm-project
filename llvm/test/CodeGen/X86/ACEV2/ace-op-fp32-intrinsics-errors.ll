; RUN: split-file %s %t
; RUN: not llc < %t/top1ps.ll -mtriple=x86_64-unknown-unknown -mattr=+aceopfp32 2>&1 | FileCheck %s
; RUN: not llc < %t/top1ps_internal.ll -mtriple=x86_64-unknown-unknown -mattr=+aceopfp32 2>&1 | FileCheck %s

; CHECK: LLVM ERROR: invalid rounding mode for tile outer product

;--- top1ps.ll
define void @test_tile_top1ps_bad_rounding(<16 x float> %a, <16 x float> %b) {
entry:
  call void @llvm.x86.acev2.top1ps(i8 4, <16 x float> %a, <16 x float> %b, i32 3)
  ret void
}

;--- top1ps_internal.ll
define void @test_tile_top1ps_internal_bad_rounding(<16 x float> %a, <16 x float> %b) {
entry:
  %c = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %d = call x86_amx @llvm.x86.acev2.top1ps.internal(i16 16, i16 64, x86_amx %c, <16 x float> %a, <16 x float> %b, i32 3)
  ret void
}
