! RUN: not llvm-mc %s -triple=sparcv9 -mattr=+vis2 -show-encoding 2>&1 | FileCheck %s --check-prefixes=NO-VIS3B --implicit-check-not=error:
! RUN: llvm-mc %s -triple=sparcv9 -mattr=+vis3b -show-encoding | FileCheck %s --check-prefixes=VIS3B
! RUN: llvm-mc %s -triple=sparcv9 -mattr=+vis3 -show-encoding | FileCheck %s --check-prefixes=VIS3B
! RUN: llvm-mc %s -triple=sparcv9 -mattr=+vis4 -show-encoding | FileCheck %s --check-prefixes=VIS3B

!! VIS 3B instructions, with the other names GNU as accepts.

! NO-VIS3B: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3B: fpadd64 %f0, %f2, %f4                   ! encoding: [0x89,0xb0,0x08,0x42]
fpadd64 %f0, %f2, %f4
! NO-VIS3B: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3B: ldx [%g3], %efsr ! encoding: [0xc7,0x08,0xc0,0x00]
ldx [%g3], %efsr
! NO-VIS3B: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3B: fpsub64 %f56, %f58, %f60 ! encoding: [0xbb,0xb6,0x48,0xdb]
fpsub64 %f56, %f58, %f60
! NO-VIS3B: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3B: fpcmpule8 %f16, %f18, %g1 ! encoding: [0x83,0xb4,0x24,0x12]
fucmple8 %f16, %f18, %g1
! NO-VIS3B: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3B: fpcmpune8 %f18, %f20, %g2 ! encoding: [0x85,0xb4,0xa4,0x54]
fucmpne8 %f18, %f20, %g2
! NO-VIS3B: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3B: fpcmpugt8 %f20, %f22, %g3 ! encoding: [0x87,0xb5,0x25,0x16]
fucmpgt8 %f20, %f22, %g3
! NO-VIS3B: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3B: fpcmpueq8 %f22, %f24, %g4 ! encoding: [0x89,0xb5,0xa5,0x58]
fucmpeq8 %f22, %f24, %g4
! NO-VIS3B: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3B: fpcmpule8 %f16, %f18, %g1 ! encoding: [0x83,0xb4,0x24,0x12]
fpcmpule8 %f16, %f18, %g1
! NO-VIS3B: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3B: fpcmpune8 %f18, %f20, %g2 ! encoding: [0x85,0xb4,0xa4,0x54]
fpcmpune8 %f18, %f20, %g2
! NO-VIS3B: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3B: fpcmpugt8 %f20, %f22, %g3 ! encoding: [0x87,0xb5,0x25,0x16]
fpcmpugt8 %f20, %f22, %g3
! NO-VIS3B: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3B: fpcmpueq8 %f22, %f24, %g4 ! encoding: [0x89,0xb5,0xa5,0x58]
fpcmpueq8 %f22, %f24, %g4
! NO-VIS3B: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3B: fpcmpune8 %f18, %f20, %g2 ! encoding: [0x85,0xb4,0xa4,0x54]
fpcmpne8 %f18, %f20, %g2
! NO-VIS3B: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3B: fpcmpueq8 %f22, %f24, %g4 ! encoding: [0x89,0xb5,0xa5,0x58]
fpcmpeq8 %f22, %f24, %g4
! NO-VIS3B: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3B: ldx [%g3+%g1], %efsr ! encoding: [0xc7,0x08,0xc0,0x01]
ldx [%g3+%g1], %efsr
! NO-VIS3B: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3B: ldx [%g3+8], %efsr ! encoding: [0xc7,0x08,0xe0,0x08]
ldx [%g3+8], %efsr
