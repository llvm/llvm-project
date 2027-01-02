! RUN: not llvm-mc %s -triple=sparcv9 -mattr=+vis4 2>&1 >/dev/null | FileCheck %s --check-prefixes=NO-SUBXC,NO-DICTUNP --implicit-check-not=error:
! RUN: not llvm-mc %s -triple=sparcv9 -mattr=+subxc 2>&1 >/dev/null | FileCheck %s --check-prefixes=NO-VIS4,NO-DICTUNP --implicit-check-not=error:
! RUN: not llvm-mc %s -triple=sparcv9 -mattr=+dictunp 2>&1 >/dev/null | FileCheck %s --check-prefixes=NO-VIS4,NO-SUBXC --implicit-check-not=error:
! RUN: not llvm-mc %s -triple=sparcv9 -mattr=+osa2015 2>&1 >/dev/null | FileCheck %s --check-prefixes=NO-DICTUNP --implicit-check-not=error:
! RUN: llvm-mc %s -triple=sparcv9 -mattr=+osa2017 -show-encoding | FileCheck %s --check-prefixes=OSA2017
! RUN: not llvm-mc %s -triple=sparcv9 -mattr=+osa2017,-dictunp 2>&1 >/dev/null | FileCheck %s --check-prefixes=NO-DICTUNP --implicit-check-not=error:

!! vis4 and subxc each enable their own instructions, and osa2015 implies
!! both. osa2017 implies dictunp, and -dictunp still turns it off.

! NO-VIS4: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: fpadd8 %f2, %f4, %f8 ! encoding: [0x91,0xb0,0xa4,0x84]
fpadd8 %f2, %f4, %f8

! NO-SUBXC: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: subxc %g1, %g2, %g3 ! encoding: [0x87,0xb0,0x48,0x22]
subxc %g1, %g2, %g3

! NO-DICTUNP: :[[#@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! OSA2017: dictunpack %f32, 5, %f34 ! encoding: [0x87,0xb0,0x43,0x85]
dictunpack %f32, 5, %f34
