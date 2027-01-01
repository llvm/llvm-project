# REQUIRES: x86_64-linux

## Check that BOLT materializes an explicit tail call for functions connected
## by an implicit fall-through so they can be moved independently.

# RUN: split-file %s %t.dir
# RUN: llvm-mc -filetype=obj -triple x86_64-unknown-linux-gnu \
# RUN:   %t.dir/input.s -o %t.dir/input.o
# RUN: %clang %cflags -no-pie %t.dir/input.o -o %t.dir/input.exe \
# RUN:   -Wl,--no-dynamic-linker -Wl,-q -Wl,-e,_start
# RUN: %t.dir/input.exe
# RUN: llvm-bolt %t.dir/input.exe -o %t.dir/output.exe \
# RUN:   --reorder-functions=user --function-order=%t.dir/order.txt
# RUN: %t.dir/output.exe
# RUN: llvm-nm -n %t.dir/output.exe | FileCheck %s --check-prefix=NM
# RUN: llvm-objdump -d --no-show-raw-insn \
# RUN:   --disassemble-symbols=fallthrough_source,terminated_source %t.dir/output.exe \
# RUN:   | FileCheck %s --check-prefix=DISASM

# NM:      T fallthrough_source
# NM-NEXT: T poison
# NM-NEXT: T fallthrough_target
# DISASM-LABEL: <fallthrough_source>:
# DISASM:       jmp {{.*}} <fallthrough_target>
# DISASM-LABEL: <terminated_source>:
# DISASM-NEXT:  ret
# DISASM-NOT:   jmp

## A PLT call can return across a function boundary. An undecodable byte
## on an unreachable path must not let BOLT move the skipped function's
## continuation, even if the original text is overwritten with traps.
# RUN: llvm-mc -filetype=obj -triple x86_64 %t.dir/call.s -o %t.dir/call.o
# RUN: %clang %cflags -no-pie -nostdlib %t.dir/call.o -lc -Wl,-q -o %t.dir/call
# RUN: %t.dir/call
# RUN: llvm-bolt %t.dir/call -o %t.dir/call.bolt --trap-old-code \
# RUN:   --reorder-functions=user --function-order=%t.dir/call.order
# RUN: %t.dir/call.bolt
# RUN: llvm-objdump -d --no-show-raw-insn --disassemble-symbols=caller \
# RUN:   %t.dir/call.bolt | FileCheck %s --check-prefix=CALL
# CALL-LABEL: <caller>:
# CALL:       callq {{.*}} <getpid@
# CALL-NEXT:  jmp {{.*}} <resume>

## The same continuation must be preserved if the caller is not moved.
# RUN: llvm-bolt %t.dir/call -o %t.dir/skip --skip-funcs=caller --trap-old-code
# RUN: %t.dir/skip

## Preserve an INT3 on the untaken path. Unknown padding and incomplete
## instructions must stay in place when the original text is available.
# RUN: llvm-mc -filetype=obj -triple x86_64 %t.dir/padding.s -o %t.dir/padding.o
# RUN: ld.lld -q %t.dir/padding.o -o %t.dir/padding
# RUN: llvm-bolt %t.dir/padding -o %t.dir/padding.bolt --trap-old-code
# RUN: llvm-objdump -d --no-show-raw-insn --disassemble-symbols=conditional \
# RUN:   %t.dir/padding.bolt | FileCheck %s --check-prefix=TRAP
# TRAP-LABEL: <conditional>:
# TRAP:       jne
# TRAP-NEXT:  int3
# RUN: llvm-nm -n %t.dir/padding %t.dir/padding.bolt | FileCheck %s --check-prefix=PIN
# PIN-LABEL: padding:
# PIN: [[FIRST:[0-9a-f]+]] T with_gap
# PIN: [[SECOND:[0-9a-f]+]] T partial
# PIN: [[THIRD:[0-9a-f]+]] T after_partial
# PIN-LABEL: padding.bolt:
# PIN: [[FIRST]] T with_gap
# PIN: [[SECOND]] T partial
# PIN: [[THIRD]] T after_partial

## In strict mode both diagnostics must be reported in input order.
# RUN: not llvm-bolt %t.dir/padding -o %t.dir/strict --strict --thread-count=4 2>&1 \
# RUN:   | FileCheck %s --check-prefix=STRICT
# STRICT: cannot preserve fall-through from with_gap to partial: non-NOP padding
# STRICT-NEXT: {{.*}}cannot preserve fall-through from partial to after_partial: incomplete instruction
# STRICT-NOT: cannot preserve fall-through from dead_cycle

## Exercise continuations through code that cannot be rewritten. Overwrite
## moved code with traps so stale references cannot pass by accident.
# RUN: llvm-mc -filetype=obj -triple x86_64 %t.dir/skipped.s -o %t.dir/skipped.o
# RUN: ld.lld -q %t.dir/skipped.o -o %t.dir/skipped
# RUN: %t.dir/skipped
# RUN: llvm-bolt %t.dir/skipped -o %t.dir/skipped.bolt --lite=0 \
# RUN:   --skip-funcs=parent,prefix --trap-old-code --reorder-functions=user \
# RUN:   --function-order=%t.dir/skipped.order
# RUN: %t.dir/skipped.bolt

## A pinned entry must still honor --trap-avx512.
# RUN: llvm-mc -filetype=obj -triple x86_64 %t.dir/avx.s -o %t.dir/avx.o
# RUN: ld.lld -q %t.dir/avx.o -o %t.dir/avx
# RUN: llvm-bolt %t.dir/avx -o %t.dir/avx.bolt --lite=0 --skip-funcs=before_avx \
# RUN:   --trap-avx512
# RUN: llvm-objdump -d --no-show-raw-insn --disassemble-symbols=avx \
# RUN:   %t.dir/avx.bolt | FileCheck %s --check-prefix=AVX
# AVX-LABEL: <avx>:
# AVX-NEXT:  ud2

#--- avx.s
.text
.globl _start
.type _start, @function
_start:
  callq avx
  ud2
.size _start, .-_start

.globl before_avx
.type before_avx, @function
before_avx:
  nop
.size before_avx, .-before_avx

.globl avx
.type avx, @function
avx:
  vpxord %zmm0, %zmm0, %zmm0
  retq
.size avx, .-avx

## With resumable breakpoints, both a trap-only callee and its caller
## need continuations. Preserve any code following a trap in the gap.
# RUN: llvm-mc -filetype=obj -triple x86_64 %t.dir/resume.s -o %t.dir/resume.o
# RUN: ld.lld -q %t.dir/resume.o -o %t.dir/resume
# RUN: llvm-bolt %t.dir/resume -o %t.dir/resume.bolt --terminal-trap=false
# RUN: llvm-objdump -d --no-show-raw-insn %t.dir/resume.bolt \
# RUN:   | FileCheck %s --check-prefix=RESUME
# RESUME-LABEL: <_start>:
# RESUME:       callq {{.*}} <helper>
# RESUME-NEXT:  jmp {{.*}} <after_call>
# RESUME-LABEL: <helper>:
# RESUME-NEXT:  int3
# RESUME-NEXT:  jmp {{.*}} <after_trap>
# RUN: llvm-nm -n %t.dir/resume %t.dir/resume.bolt | FileCheck %s --check-prefix=GAP
# GAP-LABEL: resume:
# GAP: [[BEFORE:[0-9a-f]+]] T before_gap
# GAP: [[AFTER:[0-9a-f]+]] T after_gap
# GAP-LABEL: resume.bolt:
# GAP: [[BEFORE]] T before_gap
# GAP: [[AFTER]] T after_gap

#--- resume.s
.text
.globl _start
.type _start, @function
_start:
  callq helper
.size _start, .-_start
.globl after_call
.type after_call, @function
after_call:
  retq
.size after_call, .-after_call
.globl helper
.type helper, @function
helper:
  int3
.size helper, .-helper
.globl after_trap
.type after_trap, @function
after_trap:
  retq
.size after_trap, .-after_trap
.globl before_gap
.type before_gap, @function
before_gap:
  xorl %eax, %eax
.size before_gap, .-before_gap
  int3
.globl after_gap
.type after_gap, @function
after_gap:
  retq
.size after_gap, .-after_gap

#--- input.s
  .text

  .globl _start
  .type _start, @function
  .p2align 4
_start:
  callq fallthrough_source
  movq $60, %rax
  syscall
  ud2
  .size _start, .-_start

  .globl fallthrough_source
  .type fallthrough_source, @function
  .p2align 4
fallthrough_source:
  xorl %edi, %edi
  .size fallthrough_source, .-fallthrough_source

  # Keep this alignment padding outside fallthrough_source's symbol size.
  # Execution intentionally crosses it to reach fallthrough_target.
  .p2align 4
  .globl fallthrough_target
  .type fallthrough_target, @function
fallthrough_target:
  retq
  .size fallthrough_target, .-fallthrough_target

  .globl poison
  .type poison, @function
  .p2align 4
poison:
  movl $1, %edi
  retq
  .size poison, .-poison

  # The padding after this terminator must not be mistaken for a fall-through.
  .globl terminated_source
  .type terminated_source, @function
  .p2align 4
terminated_source:
  retq
  .size terminated_source, .-terminated_source

  .p2align 4
  .globl terminated_target
  .type terminated_target, @function
terminated_target:
  retq
  .size terminated_target, .-terminated_target

#--- order.txt
_start
fallthrough_source
poison
fallthrough_target
terminated_source
terminated_target

#--- call.s
.text
.globl _start
.type _start, @function
_start:
  callq caller
  movl $60, %eax
  syscall
  ud2
.size _start, .-_start

.globl caller
.type caller, @function
caller:
  pushq %rax
  callq getpid@PLT
.size caller, .-caller

.globl resume
.type resume, @function
resume:
  popq %rax
  callq bad
  retq
.size resume, .-resume

.globl bad
.type bad, @function
bad:
  jmp .Lvalid
  .byte 0x06
.Lvalid:
  xorl %edi, %edi
.size bad, .-bad

.globl last
.type last, @function
last:
  retq
.size last, .-last

.globl poison
.type poison, @function
poison:
  movl $1, %edi
  movl $60, %eax
  syscall
  ud2
.size poison, .-poison

#--- call.order
_start
caller
poison
resume
bad
last

#--- padding.s
.text
.globl _start
.type _start, @function
_start:
  retq
.size _start, .-_start

.globl conditional
.type conditional, @function
conditional:
  test %eax, %eax
  jne conditional
.size conditional, .-conditional
  int3

.globl with_gap
.type with_gap, @function
with_gap:
  xor %eax, %eax
.size with_gap, .-with_gap
  .zero 4

.globl partial
.type partial, @function
partial:
  xor %edi, %edi
  .byte 0
.size partial, .-partial

.globl after_partial
.type after_partial, @function
after_partial:
  retq
.size after_partial, .-after_partial

.globl dead_cycle
.type dead_cycle, @function
dead_cycle:
  retq
.Ldead:
  test %eax, %eax
  jne .Ldead
.size dead_cycle, .-dead_cycle
  .zero 4
.globl after_dead
.type after_dead, @function
after_dead:
  retq
.size after_dead, .-after_dead

#--- skipped.order
_start
branch_gap
referenced_gap
fail
after_branch
after_gap

#--- skipped.s
.text
.macro function name
  .globl \name
  .type \name, @function
\name:
.endm

function _start
  callq split_mov
  callq alternate
  callq short_call
  callq bridge
  callq branch_gap
  test %edi, %edi
  jne fail
  callq referenced_gap
  movl $60, %eax
  syscall
  ud2
.size _start, .-_start

# The immediate byte of movb $0xcc, %al is outside the symbol, not an INT3.
function split_mov
  .byte 0xb0
.size split_mov, .-split_mov
  .byte 0xcc
function after_mov
  retq
.size after_mov, .-after_mov

# A secondary entry reaches the trailing NOP after a return.
function parent
  retq
function alternate
  nop
.size alternate, .-alternate
.size parent, .-parent
function after_parent
  retq
.size after_parent, .-after_parent

# A relocation in the gap forces BOLT to leave this function in place.
function short_call
  pushq %rax
.size short_call, .-short_call
  callq helper
function after_call
  popq %rax
  retq
.size after_call, .-after_call
function helper
  retq
.size helper, .-helper

# Keeping bridge in place must also preserve its short branch destination.
function prefix
  xorl %edi, %edi
.size prefix, .-prefix
function bridge
  .byte 0xeb, 1
.size bridge, .-bridge
function gap
  retq
.size gap, .-gap
function dest
  retq
.size dest, .-dest

# Both the taken path and the fall-through cross the same NOP.
function branch_gap
  xorl %edi, %edi
  je .Lend
  movl $1, %edi
.size branch_gap, .-branch_gap
.Lend:
  nop
function after_branch
  retq
.size after_branch, .-after_branch

# A reference to the second NOP must not hide the continuation.
function referenced_gap
  xorl %edi, %edi
.size referenced_gap, .-referenced_gap
  nop
.Lgap:
  nop
function after_gap
  retq
.size after_gap, .-after_gap
function other
  jmp .Lgap
.size other, .-other

function fail
  movl $1, %edi
  movl $60, %eax
  syscall
  ud2
.size fail, .-fail
