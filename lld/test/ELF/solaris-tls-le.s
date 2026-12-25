# REQUIRES: x86
## The Solaris runtime linker rounds the size of the static TLS block up to 16
## (64-bit) or 8 (32-bit) regardless of p_align.

# RUN: rm -rf %t && split-file %s %t && cd %t
# RUN: llvm-mc -filetype=obj -triple=x86_64 64.s -o 64.o
# RUN: ld.lld -m elf_x86_64_sol2 64.o -o 64
# RUN: llvm-readelf -hl 64 | FileCheck %s --check-prefixes=HDR,HDR64
# RUN: llvm-objdump --no-print-imm-hex -d --no-show-raw-insn 64 | FileCheck %s --check-prefix=SOL64
# RUN: ld.lld -m elf_x86_64 64.o -o 64.sysv
# RUN: llvm-objdump --no-print-imm-hex -d --no-show-raw-insn 64.sysv | FileCheck %s --check-prefix=SYSV64

## The OS/ABI is inferred from the input files without -m.
# RUN: llvm-mc -filetype=obj -triple=x86_64-solaris 64.s -o 64.sol.o
# RUN: ld.lld 64.sol.o -o 64.infer
# RUN: llvm-objdump --no-print-imm-hex -d --no-show-raw-insn 64.infer | FileCheck %s --check-prefix=SOL64

# RUN: llvm-mc -filetype=obj -triple=i386 32.s -o 32.o
# RUN: ld.lld -m elf_i386_sol2 32.o -o 32
# RUN: llvm-readelf -hl 32 | FileCheck %s --check-prefixes=HDR,HDR32
# RUN: llvm-objdump --no-print-imm-hex -d --no-show-raw-insn 32 | FileCheck %s --check-prefix=SOL32

# HDR:   OS/ABI: {{ *}}UNIX - Solaris
# HDR64: TLS {{.*}} 0x000008 0x000018 R 0x8
# HDR32: TLS {{.*}} 0x00004 0x0000c R 0x4

# SOL64:  movl %fs:-32, %eax
# SYSV64: movl %fs:-24, %eax
## 4294967280 = -16
# SOL32:  movl %gs:4294967280, %eax

#--- 64.s
.globl _start
_start:
  movl %fs:a@TPOFF, %eax

.section .tdata,"awT",@progbits
.balign 8
a:
  .quad 1
.section .tbss,"awT",@nobits
.balign 8
  .space 16

#--- 32.s
.globl _start
_start:
  movl %gs:a@NTPOFF, %eax

.section .tdata,"awT",@progbits
.balign 4
a:
  .long 1
.section .tbss,"awT",@nobits
.balign 4
  .space 8
