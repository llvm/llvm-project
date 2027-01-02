! RUN: not llvm-mc %s -triple=sparcv9 -show-encoding 2>&1 | FileCheck %s --check-prefixes=NO-OSA2015 --implicit-check-not=error:
! RUN: llvm-mc %s -triple=sparcv9 -mattr=+osa2015,+mwait,+xmpmul,+xmont -show-encoding | FileCheck %s --check-prefixes=OSA2015

!! OSA 2015 (SPARC M7) instructions.

!! VIS 4 and other OSA 2015 instructions.
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: subxc %g1, %g2, %g3 ! encoding: [0x87,0xb0,0x48,0x22]
subxc %g1, %g2, %g3
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: subxccc %g1, %g2, %g3 ! encoding: [0x87,0xb0,0x48,0x62]
subxccc %g1, %g2, %g3
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: fpadd8 %f2, %f4, %f8 ! encoding: [0x91,0xb0,0xa4,0x84]
fpadd8 %f2, %f4, %f8
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: fpadds8 %f8, %f10, %f12 ! encoding: [0x99,0xb2,0x24,0xca]
fpadds8 %f8, %f10, %f12
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: fpaddus8 %f12, %f14, %f16 ! encoding: [0xa1,0xb3,0x24,0xee]
fpaddus8 %f12, %f14, %f16
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: fpaddus16 %f16, %f18, %f20 ! encoding: [0xa9,0xb4,0x24,0x72]
fpaddus16 %f16, %f18, %f20
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: fpcmple8 %f2, %f4, %g1 ! encoding: [0x83,0xb0,0x86,0x84]
fpcmple8 %f2, %f4, %g1
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: fpcmpgt8 %f4, %f6, %g2 ! encoding: [0x85,0xb1,0x07,0x86]
fpcmpgt8 %f4, %f6, %g2
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: fpcmpule16 %f6, %f8, %g3 ! encoding: [0x87,0xb1,0xa5,0xc8]
fpcmpule16 %f6, %f8, %g3
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: fpcmpugt16 %f8, %f10, %g4 ! encoding: [0x89,0xb2,0x25,0x6a]
fpcmpugt16 %f8, %f10, %g4
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: fpcmpule32 %f10, %f12, %g5 ! encoding: [0x8b,0xb2,0xa5,0xec]
fpcmpule32 %f10, %f12, %g5
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: fpcmpugt32 %f12, %f14, %g6 ! encoding: [0x8d,0xb3,0x25,0x8e]
fpcmpugt32 %f12, %f14, %g6
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: fpmax8 %f14, %f16, %f18 ! encoding: [0xa5,0xb3,0xa3,0xb0]
fpmax8 %f14, %f16, %f18
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: fpmax16 %f18, %f20, %f22 ! encoding: [0xad,0xb4,0xa3,0xd4]
fpmax16 %f18, %f20, %f22
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: fpmax32 %f22, %f24, %f26 ! encoding: [0xb5,0xb5,0xa3,0xf8]
fpmax32 %f22, %f24, %f26
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: fpmaxu8 %f26, %f28, %f30 ! encoding: [0xbd,0xb6,0xab,0xbc]
fpmaxu8 %f26, %f28, %f30
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: fpmaxu16 %f30, %f32, %f34 ! encoding: [0x87,0xb7,0xab,0xc1]
fpmaxu16 %f30, %f32, %f34
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: fpmaxu32 %f34, %f36, %f38 ! encoding: [0x8f,0xb0,0xeb,0xe5]
fpmaxu32 %f34, %f36, %f38
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: fpmin8 %f38, %f40, %f42 ! encoding: [0x97,0xb1,0xe3,0x49]
fpmin8 %f38, %f40, %f42
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: fpmin16 %f42, %f44, %f46 ! encoding: [0x9f,0xb2,0xe3,0x6d]
fpmin16 %f42, %f44, %f46
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: fpmin32 %f46, %f48, %f50 ! encoding: [0xa7,0xb3,0xe3,0x91]
fpmin32 %f46, %f48, %f50
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: fpminu8 %f50, %f52, %f54 ! encoding: [0xaf,0xb4,0xeb,0x55]
fpminu8 %f50, %f52, %f54
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: fpminu16 %f54, %f56, %f58 ! encoding: [0xb7,0xb5,0xeb,0x79]
fpminu16 %f54, %f56, %f58
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: fpminu32 %f58, %f60, %f62 ! encoding: [0xbf,0xb6,0xeb,0x9d]
fpminu32 %f58, %f60, %f62
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: fpsub8 %f2, %f4, %f6 ! encoding: [0x8d,0xb0,0xaa,0x84]
fpsub8 %f2, %f4, %f6
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: fpsubs8 %f6, %f8, %f10 ! encoding: [0x95,0xb1,0xaa,0xc8]
fpsubs8 %f6, %f8, %f10
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: fpsubus8 %f10, %f12, %f14 ! encoding: [0x9d,0xb2,0xaa,0xec]
fpsubus8 %f10, %f12, %f14
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: fpsubus16 %f14, %f16, %f18 ! encoding: [0xa5,0xb3,0xaa,0x70]
fpsubus16 %f14, %f16, %f18
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: faligndata %g0, %f62, %f4, %f62 ! encoding: [0xbf,0xb0,0x09,0x24]
faligndata %g0, %f62, %f4, %f62
! NO-OSA2015: :[[#@LINE+2]]:5: error: invalid register name
! OSA2015: rd %asr14, %g1 ! encoding: [0x83,0x43,0x80,0x00]
rd %mcdper, %g1
! NO-OSA2015: :[[#@LINE+2]]:13: error: invalid register name
! OSA2015: wr %g1, 3, %asr14 ! encoding: [0x9d,0x80,0x60,0x03]
wr %g1, 3, %mcdper
! NO-OSA2015: :[[#@LINE+2]]:15: error: invalid register name
! OSA2015: wr %g1, %g2, %asr14 ! encoding: [0x9d,0x80,0x40,0x02]
wr %g1, %g2, %mcdper
! NO-OSA2015: :[[#@LINE+2]]:7: error: invalid register name
! OSA2015: rdpr %pmcdper, %l3 ! encoding: [0xa7,0x55,0xc0,0x00]
rdpr %pmcdper, %l3
! NO-OSA2015: :[[#@LINE+2]]:17: error: invalid register name
! OSA2015: wrpr %g1, %g2, %pmcdper ! encoding: [0xaf,0x90,0x40,0x02]
wrpr %g1, %g2, %pmcdper
! NO-OSA2015: :[[#@LINE+2]]:19: error: invalid register name
! OSA2015: wrpr %g1, 666, %pmcdper ! encoding: [0xaf,0x90,0x62,0x9a]
wrpr %g1, 0x29a, %pmcdper

!! mwait.
! NO-OSA2015: :[[#@LINE+2]]:13: error: invalid register name
! OSA2015: wr %g2, 3, %asr28 ! encoding: [0xb9,0x80,0xa0,0x03]
wr %g2, 3, %mwait
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: mwait %g1 ! encoding: [0xb9,0x80,0x00,0x01]
mwait %g1
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: mwait 3 ! encoding: [0xb9,0x80,0x20,0x03]
mwait 3

!! XOR multiple precision multiply and Montgomery instructions.
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: xmpmul 0 ! encoding: [0x83,0xb0,0x29,0x00]
xmpmul 0
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: xmpmul 31 ! encoding: [0x83,0xb0,0x29,0x1f]
xmpmul 31
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: xmontmul 0 ! encoding: [0x83,0xb0,0x29,0x20]
xmontmul 0
! NO-OSA2015: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2015: xmontsqr 31 ! encoding: [0x83,0xb0,0x29,0x5f]
xmontsqr 31
