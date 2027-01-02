; RUN: llc < %s -verify-machineinstrs -mtriple=x86_64-unknown-unknown --show-mc-encoding -mattr=+aceopfp32 | FileCheck %s

define void @test_tile_top1ps(<16 x float> %a, <16 x float> %b) #0 {
; CHECK-LABEL: test_tile_top1ps:
; CHECK:       # %bb.0: # %entry
; CHECK-NEXT:    top1ps %zmm1, %zmm0, %tmm4 # encoding: [0x62,0xf2,0x74,0x48,0x48,0xe0]
; CHECK-NEXT:    vzeroupper # encoding: [0xc5,0xf8,0x77]
; CHECK-NEXT:    retq # encoding: [0xc3]
entry:
  call void @llvm.x86.acev2.top1ps(i8 4, <16 x float> %a, <16 x float> %b, i32 4)
  ret void
}

define void @test_tile_top1ps_rn(<16 x float> %a, <16 x float> %b) #0 {
; CHECK-LABEL: test_tile_top1ps_rn:
; CHECK:       # %bb.0: # %entry
; CHECK-NEXT:    top1ps {rn-sae}, %zmm1, %zmm0, %tmm4 # encoding: [0x62,0xf2,0x74,0x18,0x48,0xe0]
; CHECK-NEXT:    vzeroupper # encoding: [0xc5,0xf8,0x77]
; CHECK-NEXT:    retq # encoding: [0xc3]
entry:
  call void @llvm.x86.acev2.top1ps(i8 4, <16 x float> %a, <16 x float> %b, i32 8)
  ret void
}

define void @test_tile_top1ps_rd(<16 x float> %a, <16 x float> %b) #0 {
; CHECK-LABEL: test_tile_top1ps_rd:
; CHECK:       # %bb.0: # %entry
; CHECK-NEXT:    top1ps {rd-sae}, %zmm1, %zmm0, %tmm4 # encoding: [0x62,0xf2,0x74,0x38,0x48,0xe0]
; CHECK-NEXT:    vzeroupper # encoding: [0xc5,0xf8,0x77]
; CHECK-NEXT:    retq # encoding: [0xc3]
entry:
  call void @llvm.x86.acev2.top1ps(i8 4, <16 x float> %a, <16 x float> %b, i32 9)
  ret void
}

define void @test_tile_top1ps_ru(<16 x float> %a, <16 x float> %b) #0 {
; CHECK-LABEL: test_tile_top1ps_ru:
; CHECK:       # %bb.0: # %entry
; CHECK-NEXT:    top1ps {ru-sae}, %zmm1, %zmm0, %tmm4 # encoding: [0x62,0xf2,0x74,0x58,0x48,0xe0]
; CHECK-NEXT:    vzeroupper # encoding: [0xc5,0xf8,0x77]
; CHECK-NEXT:    retq # encoding: [0xc3]
entry:
  call void @llvm.x86.acev2.top1ps(i8 4, <16 x float> %a, <16 x float> %b, i32 10)
  ret void
}

define void @test_tile_top1ps_rz(<16 x float> %a, <16 x float> %b) #0 {
; CHECK-LABEL: test_tile_top1ps_rz:
; CHECK:       # %bb.0: # %entry
; CHECK-NEXT:    top1ps {rz-sae}, %zmm1, %zmm0, %tmm4 # encoding: [0x62,0xf2,0x74,0x78,0x48,0xe0]
; CHECK-NEXT:    vzeroupper # encoding: [0xc5,0xf8,0x77]
; CHECK-NEXT:    retq # encoding: [0xc3]
entry:
  call void @llvm.x86.acev2.top1ps(i8 4, <16 x float> %a, <16 x float> %b, i32 11)
  ret void
}

attributes #0 = { nounwind noinline }
