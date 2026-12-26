; RUN: llc < %s -verify-machineinstrs -mtriple=x86_64-unknown-unknown --show-mc-encoding -mattr=+aceopfp16 | FileCheck %s

define void @test_tile_top2phps(<32 x half> %a, <32 x half> %b) #0 {
; CHECK-LABEL: test_tile_top2phps:
; CHECK:       # %bb.0: # %entry
; CHECK-NEXT:    top2phps %zmm1, %zmm0, %tmm4 # encoding: [0x62,0xf2,0x77,0x48,0x5c,0xe0]
; CHECK-NEXT:    vzeroupper # encoding: [0xc5,0xf8,0x77]
; CHECK-NEXT:    retq # encoding: [0xc3]
entry:
  call void @llvm.x86.acev2.top2phps(i8 4, <32 x half> %a, <32 x half> %b)
  ret void
}

attributes #0 = { nounwind noinline }
