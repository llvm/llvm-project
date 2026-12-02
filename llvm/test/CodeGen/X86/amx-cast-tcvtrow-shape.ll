; RUN: llc < %s -mtriple=x86_64-unknown-unknown -mattr=+amx-tile,+amx-bf16,+avx10.2,+amx-avx512 -verify-machineinstrs | FileCheck %s

; The tile loaded for the cast takes the shape of the intrinsic consuming it.

define <16 x float> @cast_feeds_tcvtrow(ptr %p) {
; CHECK-LABEL: cast_feeds_tcvtrow:
; CHECK:       movb $8, {{.*}}(%rsp)
; CHECK:       movw $32, {{.*}}(%rsp)
; CHECK:       ldtilecfg
; CHECK:       tcvtrowd2ps
  %v = load <256 x i32>, ptr %p, align 64
  %t = call x86_amx @llvm.x86.cast.vector.to.tile.v256i32(<256 x i32> %v)
  %r = call <16 x float> @llvm.x86.tcvtrowd2ps.internal(i16 8, i16 32, x86_amx %t, i32 0)
  ret <16 x float> %r
}

declare x86_amx @llvm.x86.cast.vector.to.tile.v256i32(<256 x i32>)
declare <16 x float> @llvm.x86.tcvtrowd2ps.internal(i16, i16, x86_amx, i32)
