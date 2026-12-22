# REQUIRES: x86
## Test symbols that change between relocation scanning and the final layout.

# RUN: rm -rf %t && split-file %s %t && cd %t
# RUN: llvm-mc -filetype=obj -triple=x86_64 a.s -o a.o
# RUN: ld.lld -pie a.o -o a
# RUN: llvm-objdump -dRt --no-show-raw-insn a | FileCheck %s --check-prefix=ABS
# RUN: llvm-mc -filetype=obj -triple=x86_64 b.s -o b.o
# RUN: ld.lld -T b.lds b.o -o b
# RUN: llvm-objdump -dst -j .text -j .got --no-show-raw-insn b | FileCheck %s --check-prefix=SEC

## __bss_start has a section during scanning, and becomes absolute as there is no .bss.
# ABS:      0000000000000000 g *ABS* 0000000000000000 __bss_start
# ABS:      OFFSET
# ABS-NEXT: [[#%.16x,GOT:]] R_X86_64_RELATIVE *ABS*{{$}}
# ABS-NEXT: R_X86_64_RELATIVE *ABS*{{$}}
# ABS-EMPTY:
# ABS:      <_start>:
# ABS-NEXT:   leaq {{.*}} # 0x0 <__bss_start>
# ABS-NEXT:   callq 0x0 <__bss_start>
# ABS-NEXT:   leaq {{.*}} # 0x0 <__bss_start>
# ABS-NEXT:   addq {{.*}} # 0x[[#%x,GOT]] <

## foo is absolute during scanning, as baz is not yet assigned, and gets a section
## afterwards. GOTPCRELX is not relaxed.
# SEC:      0000000000000007 g .data 0000000000000000 foo
# SEC:      Contents of section .got:
# SEC-NEXT:   0008 07000000 00000000
# SEC:      <_start>:
# SEC-NEXT:   movq {{.*}} # 0x8

#--- a.s
.globl _start
_start:
  leaq __bss_start(%rip), %rax
  call __bss_start@PLT
  movq __bss_start@GOTPCREL(%rip), %rax
  addq __bss_start@GOTPCREL(%rip), %rax

.data
  .quad __bss_start

#--- b.s
.globl _start
_start:
  movq foo@GOTPCREL(%rip), %rax

#--- b.lds
SECTIONS {
  .text : ONLY_IF_RO { foo = baz; *(.text) }
  .data : { baz = .; *(.data) }
}
