## Check that the trampoline emitted by --hugify starts with a BTI landing pad
## when the binary uses BTI: the hugify runtime library jumps to it with an
## indirect branch. A stand-in for the runtime library is assembled here, so
## that the test does not need an AArch64 host.

# REQUIRES: system-linux

# RUN: split-file %s %t
# RUN: %clang %cflags %t/main.s -o %t.exe -Wl,-q -Wl,-z,force-bti
# RUN: %clang %cflags -c %t/runtime.s -o %t.runtime.o
# RUN: llvm-bolt %t.exe -o %t.bolt --hugify --runtime-hugify-lib=%t.runtime.o \
# RUN:   | FileCheck %s --check-prefix=CHECK-BOLT
# RUN: llvm-objdump -d --no-show-raw-insn %t.bolt | FileCheck %s

# CHECK-BOLT: binary is using BTI
# CHECK-BOLT: initialization was hooked via ELF Header Entry Point

# CHECK: <__bolt_hugify_start_program>:
# CHECK-NEXT: bti c
# CHECK-NEXT: adrp x16
# CHECK-NEXT: add x16, x16
# CHECK-NEXT: br x16

#--- main.s
  .text
  .globl _start
  .type _start, %function
_start:
  bti c
  mov x8, #93
  mov x0, #0
  svc #0
  .size _start, .-_start

## Force relocation mode.
  .reloc 0, R_AARCH64_NONE

#--- runtime.s
  .text
  .globl __bolt_hugify_self
  .type __bolt_hugify_self, %function
__bolt_hugify_self:
  hint #38
  adrp x16, __bolt_hugify_start_program
  add x16, x16, :lo12:__bolt_hugify_start_program
  br x16
  .size __bolt_hugify_self, .-__bolt_hugify_self
