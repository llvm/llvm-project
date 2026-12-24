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

// A skipped source pins both continuations. A call to a trap-only
// function has no continuation, even when the callee is skipped.
// RUN: llvm-bolt %t.dir/input.exe -o %t.dir/skip.exe --trap-old-code \
// RUN:   --skip-funcs=fallthrough_source,noreturn_call,helper,branch_to_nop \
// RUN:   --reorder-functions=user \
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
// SKIP: [[END:[0-9a-f]+]] T fallthrough_end
// SKIP: [[CALL:[0-9a-f]+]] T noreturn_call
// SKIP: T after_call
// SKIP: [[HELPER:[0-9a-f]+]] T helper
// SKIP: [[NEXT:[0-9a-f]+]] T nop_continuation
// SKIP-LABEL: skip.exe:
// SKIP: [[SRC]] T fallthrough_source
// SKIP: [[DST]] T fallthrough_target
// SKIP: [[END]] T fallthrough_end
// SKIP: [[CALL]] T noreturn_call
// SKIP: [[HELPER]] T helper
// SKIP: [[NEXT]] T nop_continuation
// SKIP: T after_call

// Keep both the return address and the target of an AUIPC/JALR pair.
// RUN: llvm-bolt %t.dir/input.exe -o %t.dir/skip-call.exe --trap-old-code \
// RUN:   --skip-funcs=returning_call
// RUN: llvm-nm -n %t.dir/input.exe %t.dir/skip-call.exe \
// RUN:   | FileCheck %s --check-prefix=SKIPPEDCALL

// SKIPPEDCALL-LABEL: input.exe:
// SKIPPEDCALL: [[RETURN:[0-9a-f]+]] T returning_call
// SKIPPEDCALL: [[RESUME:[0-9a-f]+]] T resume_call
// SKIPPEDCALL: [[CALLEE:[0-9a-f]+]] T callee
// SKIPPEDCALL-LABEL: skip-call.exe:
// SKIPPEDCALL: [[RETURN]] T returning_call
// SKIPPEDCALL: [[RESUME]] T resume_call
// SKIPPEDCALL: [[CALLEE]] T callee

// A long tail call would overwrite t1, which can be live across this edge.
// RUN: not llvm-bolt %t.dir/input.exe -o %t.dir/far.exe \
// RUN:   --skip-funcs=fallthrough_target --no-huge-pages=0 2>&1 \
// RUN:   | FileCheck %s --check-prefix=FAR
// FAR: out of range of R_RISCV_JAL

// RUN: llvm-mc -triple=riscv64 -mattr=+c --defsym TRAP=1 -filetype=obj \
// RUN:   -o %t.dir/trap.o %t.dir/input.s
// RUN: ld.lld -q -e _start -o %t.dir/trap.exe %t.dir/trap.o
// RUN: llvm-bolt %t.dir/trap.exe -o %t.dir/trap.bolt
// RUN: llvm-objdump -d --no-show-raw-insn --disassemble-symbols=fallthrough_source \
// RUN:   %t.dir/trap.bolt | FileCheck %s --check-prefix=TRAP

// TRAP-LABEL: <fallthrough_source>:
// TRAP-NEXT:  li a1, 0x1
// TRAP-NEXT:  ebreak
// TRAP-NOT:   j {{.*}} <fallthrough_target>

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
// DISASM:       jal {{.*}} <callee>
// DISASM-NEXT:  j {{.*}} <resume_call>
// DISASM-LABEL: <noreturn_call>:
// DISASM:       jal {{.*}} <helper>
// DISASM-NOT:   j {{.*}} <after_call>
// DISASM-LABEL: <external_branch>:
// DISASM-NOT:   jal
// DISASM:       j {{.*}} <after_branch>

// NM:      T fallthrough_source
// NM-NEXT: T poison
// NM-NEXT: T fallthrough_target

// A skipped function cannot keep an absolute reference to a moving symbol.
// RUN: llvm-mc -triple=riscv64 -filetype=obj %t.dir/hot.s -o %t.dir/hot.o
// RUN: ld.lld -q --no-relax --defsym=__hot_start=0 --defsym=__hot_end=0 \
// RUN:   %t.dir/hot.o -o %t.dir/hot
// RUN: not llvm-bolt %t.dir/hot -o %t.dir/hot.bolt --hot-text --skip-funcs=read_hot 2>&1 \
// RUN:   | FileCheck %s --check-prefix=HOT
// HOT: cannot update reference to __hot_start in skipped RISC-V function read_hot

//--- hot.s
.text
.globl _start
.type _start, @function
_start:
  call read_hot
  li a7, 93
  ecall
  j .
.size _start, .-_start
.globl read_hot
.type read_hot, @function
read_hot:
  lui a0, %hi(__hot_start)
  addi a0, a0, %lo(__hot_start)
  ret
.size read_hot, .-read_hot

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
  call external_branch
  bnez a0, .Lexit
  call returning_call
  bnez a0, .Lexit
  call branch_to_nop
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
  .size fallthrough_target, .-fallthrough_target

  // Skipping the first entry must also keep this second continuation.
  .globl fallthrough_end
  .type fallthrough_end, @function
fallthrough_end:
  ret
  .size fallthrough_end, .-fallthrough_end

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
  .option push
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

  // A normal call can return to the next symbol.
  .globl returning_call
  .type returning_call, @function
returning_call:
  mv t0, ra
  call callee
  .size returning_call, .-returning_call

  .globl resume_call
  .type resume_call, @function
resume_call:
  li a0, 0
  jr t0
  .size resume_call, .-resume_call

  .globl callee
  .type callee, @function
callee:
  ret
  .size callee, .-callee

  // A direct call to a local function need not return.
  .globl noreturn_call
  .type noreturn_call, @function
noreturn_call:
  call helper
  nop
  .size noreturn_call, .-noreturn_call

  .globl after_call
  .type after_call, @function
after_call:
  ret
  .size after_call, .-after_call

  .globl helper
  .type helper, @function
helper:
  ebreak
  .size helper, .-helper
  .option pop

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

  // A jump to the trailing NOP bypasses the return.
  .globl branch_to_nop
  .type branch_to_nop, @function
branch_to_nop:
  beqz a0, .Ltail
  ret
.Ltail:
  nop
  .size branch_to_nop, .-branch_to_nop

  .globl nop_continuation
  .type nop_continuation, @function
nop_continuation:
  ret
  .size nop_continuation, .-nop_continuation

//--- order.txt
_start
fallthrough_source
poison
fallthrough_target
fallthrough_end
terminated_source
terminated_target
conditional
returning_call
noreturn_call
resume_call
callee
continuation
helper
after_call
external_branch
after_branch
padding_entry
padding_target
branch_to_nop
nop_continuation
