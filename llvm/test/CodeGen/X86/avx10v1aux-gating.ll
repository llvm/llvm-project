; RUN: split-file %s %t

; RUN: llc < %t/v1aux.ll -mtriple=x86_64-- -mattr=+avx10v1aux --show-mc-encoding | FileCheck %s --check-prefix=EVEX
; RUN: llc < %t/v1aux.ll -mtriple=x86_64-- -mattr=+avx10.2 --show-mc-encoding | FileCheck %s --check-prefix=EVEX
; RUN: llc < %t/v1aux.ll -mtriple=x86_64-- -mattr=+avx10v1aux,+avxvnniint8,+avxvnniint16 --show-mc-encoding | FileCheck %s --check-prefix=VEX
; RUN: llc < %t/v1aux.ll -mtriple=x86_64-- -mcpu=diamondrapids --show-mc-encoding | FileCheck %s --check-prefix=VEX

; RUN: not --crash llc < %t/v1aux.ll -mtriple=x86_64-- -mattr=+avx10.1 -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR
; RUN: not --crash llc < %t/v1aux.ll -mtriple=x86_64-- -mattr=+avx10.2,-avx10v1aux -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR
; RUN: not --crash llc < %t/v1aux.ll -mtriple=x86_64-- -mattr=+avx10v1aux,-avx10.1 -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR

; RUN: llc < %t/dpph.ll -mtriple=x86_64-- -mattr=+avx10.2 | FileCheck %s --check-prefix=DPPH
; RUN: not --crash llc < %t/dpph.ll -mtriple=x86_64-- -mattr=+avx10v1aux -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR

; ERR: Cannot select

;--- v1aux.ll
define <4 x i32> @vnni8_128(<4 x i32> %a, <16 x i8> %b, <16 x i8> %c) {
; EVEX-LABEL: vnni8_128:
; EVEX:       vpdpbssd %xmm2, %xmm1, %xmm0 # encoding: [0x62,
; VEX-LABEL: vnni8_128:
; VEX:       vpdpbssd %xmm2, %xmm1, %xmm0 # encoding: [0xc4,
  %r = call <4 x i32> @llvm.x86.avx2.vpdpbssd.128(<4 x i32> %a, <16 x i8> %b, <16 x i8> %c)
  ret <4 x i32> %r
}

define <8 x i32> @vnni16_256(<8 x i32> %a, <16 x i16> %b, <16 x i16> %c) {
; EVEX-LABEL: vnni16_256:
; EVEX:       vpdpwsud %ymm2, %ymm1, %ymm0 # encoding: [0x62,
; VEX-LABEL: vnni16_256:
; VEX:       vpdpwsud %ymm2, %ymm1, %ymm0 # encoding: [0xc4,
  %r = call <8 x i32> @llvm.x86.avx2.vpdpwsud.256(<8 x i32> %a, <16 x i16> %b, <16 x i16> %c)
  ret <8 x i32> %r
}

define <16 x i32> @vnni8_512(<16 x i32> %a, <64 x i8> %b, <64 x i8> %c) {
; EVEX-LABEL: vnni8_512:
; EVEX:       vpdpbssd %zmm2, %zmm1, %zmm0 # encoding: [0x62,
; VEX-LABEL: vnni8_512:
; VEX:       vpdpbssd %zmm2, %zmm1, %zmm0 # encoding: [0x62,
  %r = call <16 x i32> @llvm.x86.avx10.vpdpbssd.512(<16 x i32> %a, <64 x i8> %b, <64 x i8> %c)
  ret <16 x i32> %r
}

define <8 x half> @cvt2ps2phx_128(<4 x float> %a, <4 x float> %b) {
; EVEX-LABEL: cvt2ps2phx_128:
; EVEX:       vcvt2ps2phx %xmm1, %xmm0, %xmm0
; VEX-LABEL: cvt2ps2phx_128:
; VEX:       vcvt2ps2phx %xmm1, %xmm0, %xmm0
  %r = call <8 x half> @llvm.x86.avx10.mask.vcvt2ps2phx.128(<4 x float> %a, <4 x float> %b, <8 x half> zeroinitializer, i8 -1)
  ret <8 x half> %r
}

declare <4 x i32> @llvm.x86.avx2.vpdpbssd.128(<4 x i32>, <16 x i8>, <16 x i8>)
declare <8 x i32> @llvm.x86.avx2.vpdpwsud.256(<8 x i32>, <16 x i16>, <16 x i16>)
declare <16 x i32> @llvm.x86.avx10.vpdpbssd.512(<16 x i32>, <64 x i8>, <64 x i8>)
declare <8 x half> @llvm.x86.avx10.mask.vcvt2ps2phx.128(<4 x float>, <4 x float>, <8 x half>, i8)

;--- dpph.ll
define <4 x float> @dpph(<4 x float> %a, <8 x half> %b, <8 x half> %c) {
; DPPH-LABEL: dpph:
; DPPH:       vdpphps %xmm2, %xmm1, %xmm0
  %r = call <4 x float> @llvm.x86.avx10.vdpphps.128(<4 x float> %a, <8 x half> %b, <8 x half> %c)
  ret <4 x float> %r
}

declare <4 x float> @llvm.x86.avx10.vdpphps.128(<4 x float>, <8 x half>, <8 x half>)
