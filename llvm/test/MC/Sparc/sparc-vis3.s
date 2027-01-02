! RUN: not llvm-mc %s -triple=sparcv9 -show-encoding 2>&1 | FileCheck %s --check-prefixes=NO-VIS3 --implicit-check-not=error:
! RUN: llvm-mc %s -triple=sparcv9 -mattr=+vis3 -show-encoding | FileCheck %s --check-prefixes=VIS3

!! VIS 3 instructions.

! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: addxc %o0, %o1, %o2                     ! encoding: [0x95,0xb2,0x02,0x29]
addxc %o0, %o1, %o2
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: addxccc %o0, %o1, %o2                   ! encoding: [0x95,0xb2,0x02,0x69]
addxccc %o0, %o1, %o2

! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: cmask8 %o0                              ! encoding: [0x81,0xb0,0x03,0x68]
cmask8 %o0
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: cmask16 %o0                             ! encoding: [0x81,0xb0,0x03,0xa8]
cmask16 %o0
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: cmask32 %o0                             ! encoding: [0x81,0xb0,0x03,0xe8]
cmask32 %o0

! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fchksm16 %f0, %f2, %f4                  ! encoding: [0x89,0xb0,0x08,0x82]
fchksm16 %f0, %f2, %f4
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fmean16 %f0, %f2, %f4                   ! encoding: [0x89,0xb0,0x08,0x02]
fmean16 %f0, %f2, %f4

! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fhadds %f1, %f3, %f5                    ! encoding: [0x8b,0xa0,0x4c,0x23]
fhadds %f1, %f3, %f5
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fhaddd %f0, %f2, %f4                    ! encoding: [0x89,0xa0,0x0c,0x42]
fhaddd %f0, %f2, %f4
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fhsubs %f1, %f3, %f5                    ! encoding: [0x8b,0xa0,0x4c,0xa3]
fhsubs %f1, %f3, %f5
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fhsubd %f0, %f2, %f4                    ! encoding: [0x89,0xa0,0x0c,0xc2]
fhsubd %f0, %f2, %f4
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: flcmps %fcc0, %f3, %f5                  ! encoding: [0x81,0xb0,0xea,0x25]
flcmps %fcc0, %f3, %f5
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: flcmpd %fcc0, %f2, %f4                  ! encoding: [0x81,0xb0,0xaa,0x44]
flcmpd %fcc0, %f2, %f4

! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fnadds %f1, %f3, %f5                    ! encoding: [0x8b,0xa0,0x4a,0x23]
fnadds %f1, %f3, %f5
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fnaddd %f0, %f2, %f4                    ! encoding: [0x89,0xa0,0x0a,0x42]
fnaddd %f0, %f2, %f4
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fnhadds %f1, %f3, %f5                   ! encoding: [0x8b,0xa0,0x4e,0x23]
fnhadds %f1, %f3, %f5
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fnhaddd %f0, %f2, %f4                   ! encoding: [0x89,0xa0,0x0e,0x42]
fnhaddd %f0, %f2, %f4

! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fnmuls %f1, %f3, %f5                    ! encoding: [0x8b,0xa0,0x4b,0x23]
fnmuls %f1, %f3, %f5
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fnmuld %f0, %f2, %f4                    ! encoding: [0x89,0xa0,0x0b,0x42]
fnmuld %f0, %f2, %f4
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fnsmuld %f1, %f3, %f4                   ! encoding: [0x89,0xa0,0x4f,0x23]
fnsmuld %f1, %f3, %f4

! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fpadd64 %f0, %f2, %f4                   ! encoding: [0x89,0xb0,0x08,0x42]
fpadd64 %f0, %f2, %f4

! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fsll16 %f0, %f2, %f4                    ! encoding: [0x89,0xb0,0x04,0x22]
fsll16 %f0, %f2, %f4
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fsrl16 %f0, %f2, %f4                    ! encoding: [0x89,0xb0,0x04,0x62]
fsrl16 %f0, %f2, %f4
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fsll32 %f0, %f2, %f4                    ! encoding: [0x89,0xb0,0x04,0xa2]
fsll32 %f0, %f2, %f4
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fsrl32 %f0, %f2, %f4                    ! encoding: [0x89,0xb0,0x04,0xe2]
fsrl32 %f0, %f2, %f4
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fslas16 %f0, %f2, %f4                   ! encoding: [0x89,0xb0,0x05,0x22]
fslas16 %f0, %f2, %f4
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fsra16 %f0, %f2, %f4                    ! encoding: [0x89,0xb0,0x05,0x62]
fsra16 %f0, %f2, %f4
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fslas32 %f0, %f2, %f4                   ! encoding: [0x89,0xb0,0x05,0xa2]
fslas32 %f0, %f2, %f4
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fsra32 %f0, %f2, %f4                    ! encoding: [0x89,0xb0,0x05,0xe2]
fsra32 %f0, %f2, %f4

! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: lzcnt %o0, %o1                          ! encoding: [0x93,0xb0,0x02,0xe8]
lzcnt %o0, %o1
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: lzcnt %o0, %o1                          ! encoding: [0x93,0xb0,0x02,0xe8]
lzd %o0, %o1

! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: movstosw %f0, %o0                       ! encoding: [0x91,0xb0,0x22,0x60]
movstosw %f0, %o0
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: movstouw %f0, %o0                       ! encoding: [0x91,0xb0,0x22,0x20]
movstouw %f0, %o0
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: movdtox %f0, %o0                        ! encoding: [0x91,0xb0,0x22,0x00]
movdtox %f0, %o0
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: movwtos %o0, %f0                        ! encoding: [0x81,0xb0,0x23,0x28]
movwtos %o0, %f0
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: movxtod %o0, %f0                        ! encoding: [0x81,0xb0,0x23,0x08]
movxtod %o0, %f0

! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: pdistn %f0, %f2, %o0                    ! encoding: [0x91,0xb0,0x07,0xe2]
pdistn %f0, %f2, %o0

! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: umulxhi %o0, %o1, %o2                   ! encoding: [0x95,0xb2,0x02,0xc9]
umulxhi %o0, %o1, %o2
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: xmulx %o0, %o1, %o2                     ! encoding: [0x95,0xb2,0x22,0xa9]
xmulx %o0, %o1, %o2
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: xmulxhi %o0, %o1, %o2                   ! encoding: [0x95,0xb2,0x22,0xc9]
xmulxhi %o0, %o1, %o2

!! The rest of the VIS 3 instructions, with the other names GNU as accepts.

! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: ldx [%g3], %efsr ! encoding: [0xc7,0x08,0xc0,0x00]
ldx [%g3], %efsr
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fpsub64 %f56, %f58, %f60 ! encoding: [0xbb,0xb6,0x48,0xdb]
fpsub64 %f56, %f58, %f60
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fpadds16 %f58, %f60, %f62 ! encoding: [0xbf,0xb6,0xcb,0x1d]
fpadds16 %f58, %f60, %f62
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fpadds16s %f2, %f4, %f6 ! encoding: [0x8d,0xb0,0x8b,0x24]
fpadds16s %f2, %f4, %f6
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fpadds32 %f4, %f6, %f8 ! encoding: [0x91,0xb1,0x0b,0x46]
fpadds32 %f4, %f6, %f8
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fpadds32s %f6, %f8, %f10 ! encoding: [0x95,0xb1,0x8b,0x68]
fpadds32s %f6, %f8, %f10
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fpsubs16 %f8, %f10, %f12 ! encoding: [0x99,0xb2,0x0b,0x8a]
fpsubs16 %f8, %f10, %f12
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fpsubs16s %f10, %f12, %f14 ! encoding: [0x9d,0xb2,0x8b,0xac]
fpsubs16s %f10, %f12, %f14
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fpsubs32 %f12, %f14, %f16 ! encoding: [0xa1,0xb3,0x0b,0xce]
fpsubs32 %f12, %f14, %f16
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fpsubs32s %f14, %f16, %f18 ! encoding: [0xa5,0xb3,0x8b,0xf0]
fpsubs32s %f14, %f16, %f18
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fpcmpule8 %f16, %f18, %g1 ! encoding: [0x83,0xb4,0x24,0x12]
fucmple8 %f16, %f18, %g1
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fpcmpune8 %f18, %f20, %g2 ! encoding: [0x85,0xb4,0xa4,0x54]
fucmpne8 %f18, %f20, %g2
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fpcmpugt8 %f20, %f22, %g3 ! encoding: [0x87,0xb5,0x25,0x16]
fucmpgt8 %f20, %f22, %g3
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fpcmpueq8 %f22, %f24, %g4 ! encoding: [0x89,0xb5,0xa5,0x58]
fucmpeq8 %f22, %f24, %g4
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fpcmpule8 %f16, %f18, %g1 ! encoding: [0x83,0xb4,0x24,0x12]
fpcmpule8 %f16, %f18, %g1
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fpcmpune8 %f18, %f20, %g2 ! encoding: [0x85,0xb4,0xa4,0x54]
fpcmpune8 %f18, %f20, %g2
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fpcmpugt8 %f20, %f22, %g3 ! encoding: [0x87,0xb5,0x25,0x16]
fpcmpugt8 %f20, %f22, %g3
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fpcmpueq8 %f22, %f24, %g4 ! encoding: [0x89,0xb5,0xa5,0x58]
fpcmpueq8 %f22, %f24, %g4
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fpcmpune8 %f18, %f20, %g2 ! encoding: [0x85,0xb4,0xa4,0x54]
fpcmpne8 %f18, %f20, %g2
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: fpcmpueq8 %f22, %f24, %g4 ! encoding: [0x89,0xb5,0xa5,0x58]
fpcmpeq8 %f22, %f24, %g4
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: ldx [%g3+%g1], %efsr ! encoding: [0xc7,0x08,0xc0,0x01]
ldx [%g3+%g1], %efsr
! NO-VIS3: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! VIS3: ldx [%g3+8], %efsr ! encoding: [0xc7,0x08,0xe0,0x08]
ldx [%g3+8], %efsr
