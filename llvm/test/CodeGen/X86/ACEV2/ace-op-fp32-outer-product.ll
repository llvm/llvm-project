; RUN: llc < %s -mtriple=x86_64-unknown-unknown -mattr=+aceopfp32 -verify-machineinstrs | FileCheck %s
; RUN: llc < %s -mtriple=x86_64-unknown-unknown -mattr=+aceopfp32,+amx-tile -verify-machineinstrs | FileCheck %s
; RUN: llc < %s -O0 -mtriple=x86_64-unknown-unknown -mattr=+aceopfp32 -verify-machineinstrs | FileCheck %s --check-prefix=O0

define void @test_top1ps_internal(ptr %out, <16 x float> %a, <16 x float> %b) {
; CHECK-LABEL: test_top1ps_internal:
; CHECK:       ldtilecfg
; CHECK:       tilezero %tmm0
; CHECK-NEXT:  top1ps %zmm1, %zmm0, %tmm0
; CHECK-NEXT:  tilemovrow $0, %tmm0, %zmm0
; CHECK:       tilerelease
; CHECK:       retq
;
; O0-LABEL: test_top1ps_internal:
; O0:       ldtilecfg
; O0:       tilezero %tmm0
; O0:       top1ps %zmm1, %zmm0, %tmm0
; O0:       tilemovrow $0, %tmm0, %zmm0
; O0:       tilerelease
; O0:       retq
  %c = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %d = call x86_amx @llvm.x86.acev2.top1ps.internal(i16 16, i16 64, x86_amx %c, <16 x float> %a, <16 x float> %b, i32 4)
  %row0 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %d, i32 0)
  store volatile <16 x i32> %row0, ptr %out, align 64
  ret void
}

define void @test_top1ps_round_internal(ptr %out, <16 x float> %a, <16 x float> %b) {
; CHECK-LABEL: test_top1ps_round_internal:
; CHECK:       ldtilecfg
; CHECK:       tilezero %tmm0
; CHECK-NEXT:  top1ps {rz-sae}, %zmm1, %zmm0, %tmm0
; CHECK-NEXT:  tilemovrow $0, %tmm0, %zmm0
; CHECK:       tilerelease
; CHECK:       retq
;
; O0-LABEL: test_top1ps_round_internal:
; O0:       ldtilecfg
; O0:       tilezero %tmm0
; O0:       top1ps {rz-sae}, %zmm1, %zmm0, %tmm0
; O0:       tilemovrow $0, %tmm0, %zmm0
; O0:       tilerelease
; O0:       retq
  %c = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %d = call x86_amx @llvm.x86.acev2.top1ps.internal(i16 16, i16 64, x86_amx %c, <16 x float> %a, <16 x float> %b, i32 11)
  %row0 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %d, i32 0)
  store volatile <16 x i32> %row0, ptr %out, align 64
  ret void
}
