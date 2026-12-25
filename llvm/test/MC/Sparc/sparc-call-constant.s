## Test calls to an absolute address. A small address is called with
## "jmpl addr, %o7" and any other address with a relocation.
# RUN: llvm-mc %s -triple=sparc -show-encoding | FileCheck %s --check-prefix=ASM
# RUN: llvm-mc %s -triple=sparcv9 -show-encoding | FileCheck %s --check-prefix=ASM
# RUN: llvm-mc %s -triple=sparc -filetype=obj -o %t.32
# RUN: llvm-objdump -dr %t.32 | FileCheck %s --check-prefix=OBJDUMP
# RUN: llvm-mc %s -triple=sparcv9 -filetype=obj -o %t.64
# RUN: llvm-objdump -dr %t.64 | FileCheck %s --check-prefix=OBJDUMP

# ASM:      call 4      ! encoding: [0x9f,0xc0,0x20,0x04]
# ASM-NEXT: call 6      ! encoding: [0x9f,0xc0,0x20,0x06]
# ASM-NEXT: call -4     ! encoding: [0x9f,0xc0,0x3f,0xfc]
# ASM-NEXT: call 4      ! encoding: [0x9f,0xc0,0x20,0x04]
# ASM-NEXT: call -1     ! encoding: [0x9f,0xc0,0x3f,0xff]
call 4
call 6
call -4
call (2+2)
call ~0

## The immediate is a 13-bit field, and values up to 14 bits are accepted.
# ASM:      call 4096   ! encoding: [0x9f,0xc0,0x30,0x00]
# ASM-NEXT: call 8191   ! encoding: [0x9f,0xc0,0x3f,0xff]
# ASM-NEXT: call -8192  ! encoding: [0x9f,0xc0,0x20,0x00]
# ASM-NEXT: call -4097  ! encoding: [0x9f,0xc0,0x2f,0xff]
call 4096
call 8191
call -8192
call -4097

# OBJDUMP:      call 0x4
# OBJDUMP-NEXT: call 0x6
# OBJDUMP-NEXT: call -0x4
# OBJDUMP-NEXT: call 0x4
# OBJDUMP-NEXT: call -0x1
# OBJDUMP-NEXT: call -0x1000
# OBJDUMP-NEXT: call -0x1
# OBJDUMP-NEXT: call 0x0
# OBJDUMP-NEXT: call 0xfff

# ASM:      call 16384      ! encoding: [0b01AAAAAA,A,A,A]
# ASM-NEXT:                 !   fixup A - offset: 0, value: 16384, kind: fixup_sparc_call30
# ASM-NEXT: call -16385     ! encoding: [0b01AAAAAA,A,A,A]
# ASM-NEXT:                 !   fixup A - offset: 0, value: -16385, kind: fixup_sparc_call30
# ASM-NEXT: call 1048576    ! encoding: [0b01AAAAAA,A,A,A]
# ASM-NEXT:                 !   fixup A - offset: 0, value: 1048576, kind: fixup_sparc_call30
# ASM-NEXT: call 1048577    ! encoding: [0b01AAAAAA,A,A,A]
# ASM-NEXT:                 !   fixup A - offset: 0, value: 1048577, kind: fixup_sparc_call30
# ASM-NEXT: call -1048576   ! encoding: [0b01AAAAAA,A,A,A]
# ASM-NEXT:                 !   fixup A - offset: 0, value: -1048576, kind: fixup_sparc_call30
# OBJDUMP-NEXT: call 0x24
# OBJDUMP-NEXT:   R_SPARC_WDISP30 *ABS*+0x4000
# OBJDUMP-NEXT: call 0x28
# OBJDUMP-NEXT:   R_SPARC_WDISP30 *ABS*-0x4001
# OBJDUMP-NEXT: call 0x2c
# OBJDUMP-NEXT:   R_SPARC_WDISP30 *ABS*+0x100000
# OBJDUMP-NEXT: call 0x30
# OBJDUMP-NEXT:   R_SPARC_WDISP30 *ABS*+0x100001
# OBJDUMP-NEXT: call 0x34
# OBJDUMP-NEXT:   R_SPARC_WDISP30 *ABS*-0x100000
call 16384
call -16385
call 0x100000
call 0x100001
call -0x100000

## An absolute symbol defined before the call is called like a constant. One
## defined after the call is called with a relocation.
# ASM:      call 8      ! encoding: [0x9f,0xc0,0x20,0x08]
# ASM-NEXT: call bar    ! encoding: [0b01AAAAAA,A,A,A]
# ASM-NEXT:             !   fixup A - offset: 0, value: bar, kind: fixup_sparc_call30
# OBJDUMP-NEXT: call 0x8
# OBJDUMP-NEXT: call 0x3c
# OBJDUMP-NEXT:   R_SPARC_WDISP30 *ABS*+0x8
foo = 8
call foo
call bar
bar = 8
