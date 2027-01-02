! RUN: not llvm-mc %s -triple=sparcv9 -show-encoding 2>&1 | FileCheck %s --check-prefixes=NO-IMA-FJFMAU --implicit-check-not=error:
! RUN: not llvm-mc %s -triple=sparcv9 -mattr=+osa2011 -show-encoding 2>&1 | FileCheck %s --check-prefixes=NO-IMA-FJFMAU --implicit-check-not=error:
! RUN: llvm-mc %s -triple=sparcv9 -mattr=+ima,+fjfmau -show-encoding | FileCheck %s --check-prefixes=IMA-FJFMAU

!! Integer multiply-add and Fujitsu unfused multiply-add instructions.
! NO-IMA-FJFMAU: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! IMA-FJFMAU: fpmaddx %f10, %f12, %f2, %f8 ! encoding: [0x91,0xba,0x84,0x0c]
fpmaddx %f10, %f12, %f2, %f8
! NO-IMA-FJFMAU: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! IMA-FJFMAU: fpmaddxhi %f14, %f8, %f38, %f18 ! encoding: [0xa5,0xbb,0x8e,0x88]
fpmaddxhi %f14, %f8, %f38, %f18
! NO-IMA-FJFMAU: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! IMA-FJFMAU: fumadds %f23, %f25, %f27, %f29 ! encoding: [0xbb,0xfd,0xf6,0x39]
fumadds %f23, %f25, %f27, %f29
! NO-IMA-FJFMAU: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! IMA-FJFMAU: fumaddd %f22, %f24, %f26, %f28 ! encoding: [0xb9,0xfd,0xb4,0x58]
fumaddd %f22, %f24, %f26, %f28
! NO-IMA-FJFMAU: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! IMA-FJFMAU: fumsubs %f25, %f27, %f29, %f31 ! encoding: [0xbf,0xfe,0x7a,0xbb]
fumsubs %f25, %f27, %f29, %f31
! NO-IMA-FJFMAU: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! IMA-FJFMAU: fumsubd %f24, %f26, %f28, %f30 ! encoding: [0xbd,0xfe,0x38,0xda]
fumsubd %f24, %f26, %f28, %f30
! NO-IMA-FJFMAU: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! IMA-FJFMAU: fnumsubs %f1, %f3, %f5, %f7 ! encoding: [0x8f,0xf8,0x4b,0x23]
fnumsubs %f1, %f3, %f5, %f7
! NO-IMA-FJFMAU: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! IMA-FJFMAU: fnumsubd %f2, %f4, %f6, %f8 ! encoding: [0x91,0xf8,0x8d,0x44]
fnumsubd %f2, %f4, %f6, %f8
! NO-IMA-FJFMAU: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! IMA-FJFMAU: fnumadds %f3, %f5, %f7, %f9 ! encoding: [0x93,0xf8,0xcf,0xa5]
fnumadds %f3, %f5, %f7, %f9
! NO-IMA-FJFMAU: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! IMA-FJFMAU: fnumaddd %f4, %f6, %f8, %f10 ! encoding: [0x95,0xf9,0x11,0xc6]
fnumaddd %f4, %f6, %f8, %f10
