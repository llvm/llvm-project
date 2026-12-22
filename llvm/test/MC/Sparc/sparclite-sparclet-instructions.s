! RUN: not llvm-mc %s -triple=sparc -mcpu=sparclite -show-encoding 2>/dev/null | FileCheck %s --check-prefixes=SCAN,LITE
! RUN: not llvm-mc %s -triple=sparc -mcpu=sparclite -show-encoding 2>&1 >/dev/null | FileCheck %s --check-prefix=LITE-ERR
! RUN: not llvm-mc %s -triple=sparc -mcpu=sparclet -show-encoding 2>/dev/null | FileCheck %s --check-prefixes=SCAN,LET
! RUN: not llvm-mc %s -triple=sparc -mcpu=sparclet -show-encoding 2>&1 >/dev/null | FileCheck %s --check-prefix=LET-ERR
! RUN: not llvm-mc %s -triple=sparc -mcpu=v8 -show-encoding 2>&1 >/dev/null | FileCheck %s --check-prefix=V8-ERR
! RUN: not llvm-mc %s -triple=sparcv9 -show-encoding 2>&1 >/dev/null | FileCheck %s --check-prefix=V8-ERR

!! divscc is SPARClite only, scan is on both, and the rest is SPARClet only.

! LET-ERR: :[[@LINE+3]]:1: error: instruction requires a CPU feature not currently enabled
! V8-ERR: :[[@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! LITE: divscc %o0, %o1, %o2 ! encoding: [0x94,0xea,0x00,0x09]
divscc %o0, %o1, %o2
! LET-ERR: :[[@LINE+3]]:1: error: instruction requires a CPU feature not currently enabled
! V8-ERR: :[[@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! LITE: divscc %o0, 5, %o2 ! encoding: [0x94,0xea,0x20,0x05]
divscc %o0, 5, %o2

! V8-ERR: :[[@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! SCAN: scan %o0, %o1, %o2 ! encoding: [0x95,0x62,0x00,0x09]
scan %o0, %o1, %o2
! V8-ERR: :[[@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! SCAN: scan %o0, -1, %o2 ! encoding: [0x95,0x62,0x3f,0xff]
scan %o0, -1, %o2

! LITE-ERR: :[[@LINE+3]]:1: error: instruction requires a CPU feature not currently enabled
! V8-ERR: :[[@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! LET: umacd %o0, %o1, %o2 ! encoding: [0x95,0x72,0x00,0x09]
umacd %o0, %o1, %o2
! LITE-ERR: :[[@LINE+3]]:1: error: instruction requires a CPU feature not currently enabled
! V8-ERR: :[[@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! LET: umacd %o0, 5, %o2 ! encoding: [0x95,0x72,0x20,0x05]
umacd %o0, 5, %o2
! LITE-ERR: :[[@LINE+3]]:1: error: instruction requires a CPU feature not currently enabled
! V8-ERR: :[[@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! LET: umacd %o0, 5, %o2 ! encoding: [0x95,0x72,0x20,0x05]
umacd 5, %o0, %o2
! LITE-ERR: :[[@LINE+3]]:1: error: instruction requires a CPU feature not currently enabled
! V8-ERR: :[[@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! LET: smacd %o0, %o1, %o2 ! encoding: [0x95,0x7a,0x00,0x09]
smacd %o0, %o1, %o2
! LITE-ERR: :[[@LINE+3]]:1: error: instruction requires a CPU feature not currently enabled
! V8-ERR: :[[@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! LET: smacd %o0, 5, %o2 ! encoding: [0x95,0x7a,0x20,0x05]
smacd 5, %o0, %o2
! LITE-ERR: :[[@LINE+3]]:1: error: instruction requires a CPU feature not currently enabled
! V8-ERR: :[[@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! LET: umuld %o0, %o1, %o2 ! encoding: [0x94,0x4a,0x00,0x09]
umuld %o0, %o1, %o2
! LITE-ERR: :[[@LINE+3]]:1: error: instruction requires a CPU feature not currently enabled
! V8-ERR: :[[@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! LET: umuld %o0, 5, %o2 ! encoding: [0x94,0x4a,0x20,0x05]
umuld 5, %o0, %o2
! LITE-ERR: :[[@LINE+3]]:1: error: instruction requires a CPU feature not currently enabled
! V8-ERR: :[[@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! LET: smuld %o0, %o1, %o2 ! encoding: [0x94,0x6a,0x00,0x09]
smuld %o0, %o1, %o2
! LITE-ERR: :[[@LINE+3]]:1: error: instruction requires a CPU feature not currently enabled
! V8-ERR: :[[@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! LET: smuld %o0, 5, %o2 ! encoding: [0x94,0x6a,0x20,0x05]
smuld %o0, 5, %o2
! LITE-ERR: :[[@LINE+3]]:1: error: instruction requires a CPU feature not currently enabled
! V8-ERR: :[[@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! LET: shuffle %o0, %o1, %o2 ! encoding: [0x95,0x6a,0x00,0x09]
shuffle %o0, %o1, %o2
! LITE-ERR: :[[@LINE+3]]:1: error: instruction requires a CPU feature not currently enabled
! V8-ERR: :[[@LINE+2]]:1: error: instruction requires a CPU feature not currently enabled
! LET: shuffle %o0, 5, %o2 ! encoding: [0x95,0x6a,0x20,0x05]
shuffle %o0, 5, %o2
