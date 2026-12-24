// Check that BOLT materializes an explicit tail call for functions connected
// by an implicit fall-through so they can be moved independently.

// RUN: split-file %s %t.dir
// RUN: llvm-mc -triple=riscv64 -mattr=+c -filetype=obj \
// RUN:   -o %t.dir/input.o %t.dir/input.s
// RUN: ld.lld -q -e _start -o %t.dir/input.exe %t.dir/input.o
// RUN: llvm-bolt %t.dir/input.exe -o %t.dir/output.exe \
// RUN:   --reorder-blocks=none --reorder-functions=user --function-order=%t.dir/order.txt
// RUN: llvm-objdump -d --no-show-raw-insn %t.dir/output.exe \
// RUN:   | FileCheck %s --check-prefix=DISASM
// RUN: llvm-nm -n %t.dir/output.exe | FileCheck %s --check-prefix=NM

// A skipped source cannot be patched. Its continuation must stay in place.
// RUN: llvm-bolt %t.dir/input.exe -o %t.dir/skip.exe --trap-old-code \
// RUN:   --skip-funcs=fallthrough_source --reorder-functions=user \
// RUN:   --function-order=%t.dir/order.txt
// RUN: llvm-nm -n %t.dir/input.exe %t.dir/skip.exe | FileCheck %s --check-prefix=SKIP
// RUN: llvm-bolt %t.dir/input.exe -o %t.dir/padding.exe --trap-old-code \
// RUN:   --skip-funcs=padding_target
// RUN: llvm-nm -n %t.dir/input.exe %t.dir/padding.exe | FileCheck %s --check-prefix=PAD
// PAD-LABEL: input.exe:
// PAD: [[NOP:[0-9a-f]+]] T padding_entry
// PAD: [[TARGET:[0-9a-f]+]] T padding_target
// PAD-LABEL: padding.exe:
// PAD: [[NOP]] T padding_entry
// PAD: [[TARGET]] T padding_target

// SKIP-LABEL: input.exe:
// SKIP: [[SRC:[0-9a-f]+]] T fallthrough_source
// SKIP: [[DST:[0-9a-f]+]] T fallthrough_target
// SKIP-LABEL: skip.exe:
// SKIP: [[SRC]] T fallthrough_source
// SKIP: [[DST]] T fallthrough_target

// A long tail call would overwrite t1, which can be live across this edge.
// RUN: not llvm-bolt %t.dir/input.exe -o %t.dir/far.exe \
// RUN:   --skip-funcs=fallthrough_target --no-huge-pages=0 2>&1 \
// RUN:   | FileCheck %s --check-prefix=FAR
// FAR: out of range of R_RISCV_JAL

// RUN: llvm-mc -triple=riscv64 -mattr=+c --defsym TRAP=1 -filetype=obj \
// RUN:   -o %t.dir/trap.o %t.dir/input.s
// RUN: ld.lld -q -e _start -o %t.dir/trap.exe %t.dir/trap.o
// RUN: not llvm-bolt %t.dir/trap.exe -o %t.dir/trap.bolt 2>&1 \
// RUN:   | FileCheck %s --check-prefix=TRAP

// TRAP: cannot preserve fall-through from fallthrough_source to fallthrough_target: non-NOP padding

// DISASM-LABEL: <fallthrough_source>:
// DISASM:       li a1, 0x1
// DISASM-NEXT:  j {{.*}} <fallthrough_target>

// DISASM-LABEL: <terminated_source>:
// DISASM-NEXT:  ret
// DISASM-NOT:   j {{.*}} <terminated_target>
// DISASM-LABEL: <terminated_target>:
// DISASM-LABEL: <conditional>:
// DISASM:       bnez a0, {{.*}} <conditional+
// DISASM-NEXT:  j {{.*}} <continuation>

// DISASM-LABEL: <returning_call>:
// DISASM:       jal {{.*}} <helper>
// DISASM-NEXT:  j {{.*}} <after_call>
// DISASM-LABEL: <external_branch>:
// DISASM-NOT:   jal
// DISASM:       j {{.*}} <after_branch>

// NM:      T fallthrough_source
// NM-NEXT: T poison
// NM-NEXT: T fallthrough_target

//--- input.s
  .text
  .option rvc

  .globl _start
  .type _start, @function
  .p2align 2
_start:
  call fallthrough_source
  bnez a0, .Lexit
  call conditional
  bnez a0, .Lexit
  li a0, 1
  call conditional
  xori a0, a0, 2
  bnez a0, .Lexit
  call returning_call
  bnez a0, .Lexit
  call external_branch
.Lexit:
  li a7, 93
  ecall
  j .
  .size _start, .-_start

  .globl fallthrough_source
  .type fallthrough_source, @function
  .p2align 2
fallthrough_source:
  // Like glibc setjmp, pass a flag to the next entry without changing ra.
  li a1, 1
  .size fallthrough_source, .-fallthrough_source

  // Only a NOP may be skipped between the two symbols.
.ifdef TRAP
  c.ebreak
.else
  c.nop
.endif
  .globl fallthrough_target
  .type fallthrough_target, @function
fallthrough_target:
  xori a0, a1, 1
  ret
  .size fallthrough_target, .-fallthrough_target

  .globl poison
  .type poison, @function
  .p2align 2
poison:
  li a0, 1
  ret
  .size poison, .-poison

  // The padding after this terminator must not be mistaken for a fall-through.
  .globl terminated_source
  .type terminated_source, @function
  .p2align 2
terminated_source:
  ret
  .size terminated_source, .-terminated_source

  .p2align 2
  .globl terminated_target
  .type terminated_target, @function
terminated_target:
  ret
  .size terminated_target, .-terminated_target

  // The taken edge stays inside the function. Only the untaken edge
  // crosses the symbol boundary.
  .option norvc
  .globl conditional
  .type conditional, @function
conditional:
  j .Ltest
.Ltaken:
  li a0, 2
  ret
.Ltest:
  bnez a0, .Ltaken
  .size conditional, .-conditional

  .globl continuation
  .type continuation, @function
continuation:
  ret
  .size continuation, .-continuation

  .globl returning_call
  .type returning_call, @function
returning_call:
  mv t0, ra
  call helper
  .size returning_call, .-returning_call

  .globl after_call
  .type after_call, @function
after_call:
  jr t0
  .size after_call, .-after_call

  .globl helper
  .type helper, @function
helper:
  ret
  .size helper, .-helper

  .globl external_branch
  .type external_branch, @function
external_branch:
  // Both destinations are outside the function and must preserve ra.
  beqz a0, .Lafter_branch
  j poison
  .size external_branch, .-external_branch

  .globl after_branch
  .type after_branch, @function
after_branch:
.Lafter_branch:
  ret
  .size after_branch, .-after_branch

  .globl padding_entry
  .type padding_entry, @function
padding_entry:
  nop
  .size padding_entry, .-padding_entry

  .globl padding_target
  .type padding_target, @function
padding_target:
  ret
  .size padding_target, .-padding_target

//--- order.txt
_start
fallthrough_source
poison
fallthrough_target
terminated_source
terminated_target
conditional
returning_call
continuation
helper
after_call
external_branch
after_branch
padding_entry
padding_target
