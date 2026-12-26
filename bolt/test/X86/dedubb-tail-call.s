## Check that DeduBB keeps one copy of a shared ending that leaves the function
## (a tail call, a return or an indirect jump) and makes the other copies jump
## to it.

# RUN: llvm-mc -filetype=obj -triple x86_64-unknown-unknown %s -o %t.o
# RUN: ld.lld --emit-relocs -e _start %t.o -o %t.exe
# RUN: llvm-bolt %t.exe -o %t.bolt --dedubb | FileCheck %s --check-prefix=INFO
# RUN: llvm-objdump -d --no-show-raw-insn %t.bolt | FileCheck %s

## Five pairs fold: foo and bar, ret1 and ret2, ijmp1 and ijmp2, mjmp1 and
## mjmp2, nofp1 and nofp2. The shared endings are 9, 9, 10, 11 and 11 bytes,
## the jump that replaces each 5.
# INFO: BOLT-INFO: DeduBB: folded tail-call endings: 5, masters: 5, bytes saved: ~25

## foo keeps the ending. It is the master: of the two, it has the lower address.
# CHECK-LABEL: <foo>:
# CHECK-NEXT:    pushq %rbx
# CHECK-NEXT:    movl $0x1, %ebx
# CHECK-NEXT:    movq %rbx, %rdi
# CHECK-NEXT:    popq %rbx
# CHECK-NEXT:    jmp {{.*}} <callee>

## bar jumps to foo's copy of the ending.
# CHECK-LABEL: <bar>:
# CHECK-NEXT:    pushq %rbx
# CHECK-NEXT:    movl $0x2, %ebx
# CHECK-NEXT:    jmp {{.*}} <foo{{.*}}>

## baz shares only `jmp callee` with foo: 5 bytes, no smaller than the jump to
## a master, so it stays.
# CHECK-LABEL: <baz>:
# CHECK-NEXT:    movl $0x3, %edi
# CHECK-NEXT:    jmp {{.*}} <callee>

## load1 and load2 end the same way, but the load addresses memory from %rip,
## which would mean another address in the master: it stays, and the shared
## `jmp callee` alone is too small.
# CHECK-LABEL: <load1>:
# CHECK-NEXT:    movq {{.*}}(%rip), %rdi
# CHECK-NEXT:    jmp {{.*}} <callee>
# CHECK-LABEL: <load2>:
# CHECK-NEXT:    movq {{.*}}(%rip), %rdi
# CHECK-NEXT:    jmp {{.*}} <callee>

## An ending can also end in `ret`. ret1 keeps it, ret2 jumps to it.
# CHECK-LABEL: <ret1>:
# CHECK-NEXT:    movl $0x4, %ecx
# CHECK-NEXT:    movq %rbx, %rax
# CHECK-NEXT:    addq $0x8, %rsp
# CHECK-NEXT:    popq %rbx
# CHECK-NEXT:    retq
# CHECK-LABEL: <ret2>:
# CHECK-NEXT:    movl $0x5, %ecx
# CHECK-NEXT:    jmp {{.*}} <ret1{{.*}}>

## Or in an indirect tail jump through a register. ijmp1 keeps it, ijmp2 jumps
## to it.
# CHECK-LABEL: <ijmp1>:
# CHECK-NEXT:    movl $0x6, %ecx
# CHECK-NEXT:    movq %rbx, %rax
# CHECK-NEXT:    addq $0x8, %rsp
# CHECK-NEXT:    popq %rbx
# CHECK-NEXT:    jmpq *%rdx
# CHECK-LABEL: <ijmp2>:
# CHECK-NEXT:    movl $0x7, %ecx
# CHECK-NEXT:    jmp {{.*}} <ijmp1{{.*}}>

## Or through memory. mjmp1 keeps it, mjmp2 jumps to it.
# CHECK-LABEL: <mjmp1>:
# CHECK-NEXT:    movl $0x8, %ecx
# CHECK-NEXT:    movq %rbx, %rax
# CHECK-NEXT:    addq $0x8, %rsp
# CHECK-NEXT:    popq %rbx
# CHECK-NEXT:    jmpq *0x10(%rdx)
# CHECK-LABEL: <mjmp2>:
# CHECK-NEXT:    movl $0x9, %ecx
# CHECK-NEXT:    jmp {{.*}} <mjmp1{{.*}}>

## withfp keeps a frame pointer and nofp1 does not, so inside the same ending
## their unwind rules differ: the CFA is %rbp+16 in withfp and %rsp+24 in nofp1.
## An unwinder stopped in one of them would read the wrong rules for the other,
## so the ending stays in both. nofp1 and nofp2 have the same rules, and fold.
# CHECK-LABEL: <withfp>:
# CHECK-NEXT:    pushq %rbp
# CHECK-NEXT:    movq %rsp, %rbp
# CHECK-NEXT:    pushq %rbx
# CHECK-NEXT:    movl $0xa, %ecx
# CHECK-NEXT:    movq %rbx, %rax
# CHECK-NEXT:    movl $0x5, %edx
# CHECK-NEXT:    popq %rbx
# CHECK-NEXT:    popq %rbp
# CHECK-NEXT:    retq
# CHECK-LABEL: <nofp1>:
# CHECK-NEXT:    pushq %rbp
# CHECK-NEXT:    pushq %rbx
# CHECK-NEXT:    movl $0xb, %ecx
# CHECK-NEXT:    movq %rbx, %rax
# CHECK-NEXT:    movl $0x5, %edx
# CHECK-NEXT:    popq %rbx
# CHECK-NEXT:    popq %rbp
# CHECK-NEXT:    retq
# CHECK-LABEL: <nofp2>:
# CHECK-NEXT:    pushq %rbp
# CHECK-NEXT:    pushq %rbx
# CHECK-NEXT:    movl $0xc, %ecx
# CHECK-NEXT:    jmp {{.*}} <nofp1{{.*}}>

  .text
  .globl _start
  .type _start, @function
_start:
  callq foo
  callq bar
  callq baz
  callq load1
  callq load2
  callq ret1
  callq ret2
  callq ijmp1
  callq ijmp2
  callq mjmp1
  callq mjmp2
  callq withfp
  callq nofp1
  callq nofp2
  retq
  .size _start, .-_start

  .globl foo
  .type foo, @function
foo:
  pushq %rbx
  movl $1, %ebx
  movq %rbx, %rdi
  popq %rbx
  jmp callee
  .size foo, .-foo

  .globl bar
  .type bar, @function
bar:
  pushq %rbx
  movl $2, %ebx
  movq %rbx, %rdi
  popq %rbx
  jmp callee
  .size bar, .-bar

  .globl baz
  .type baz, @function
baz:
  movl $3, %edi
  jmp callee
  .size baz, .-baz

  .globl load1
  .type load1, @function
load1:
  movq value(%rip), %rdi
  jmp callee
  .size load1, .-load1

  .globl load2
  .type load2, @function
load2:
  movq value(%rip), %rdi
  jmp callee
  .size load2, .-load2

  .globl ret1
  .type ret1, @function
ret1:
  movl $4, %ecx
  movq %rbx, %rax
  addq $8, %rsp
  popq %rbx
  retq
  .size ret1, .-ret1

  .globl ret2
  .type ret2, @function
ret2:
  movl $5, %ecx
  movq %rbx, %rax
  addq $8, %rsp
  popq %rbx
  retq
  .size ret2, .-ret2

  .globl ijmp1
  .type ijmp1, @function
ijmp1:
  movl $6, %ecx
  movq %rbx, %rax
  addq $8, %rsp
  popq %rbx
  jmpq *%rdx
  .size ijmp1, .-ijmp1

  .globl ijmp2
  .type ijmp2, @function
ijmp2:
  movl $7, %ecx
  movq %rbx, %rax
  addq $8, %rsp
  popq %rbx
  jmpq *%rdx
  .size ijmp2, .-ijmp2

  .globl mjmp1
  .type mjmp1, @function
mjmp1:
  movl $8, %ecx
  movq %rbx, %rax
  addq $8, %rsp
  popq %rbx
  jmpq *16(%rdx)
  .size mjmp1, .-mjmp1

  .globl mjmp2
  .type mjmp2, @function
mjmp2:
  movl $9, %ecx
  movq %rbx, %rax
  addq $8, %rsp
  popq %rbx
  jmpq *16(%rdx)
  .size mjmp2, .-mjmp2

  .globl withfp
  .type withfp, @function
withfp:
  .cfi_startproc
  pushq %rbp
  .cfi_def_cfa_offset 16
  .cfi_offset %rbp, -16
  movq %rsp, %rbp
  .cfi_def_cfa_register %rbp
  pushq %rbx
  .cfi_offset %rbx, -24
  movl $10, %ecx
  movq %rbx, %rax
  movl $5, %edx
  popq %rbx
  popq %rbp
  .cfi_def_cfa %rsp, 8
  retq
  .cfi_endproc
  .size withfp, .-withfp

  .globl nofp1
  .type nofp1, @function
nofp1:
  .cfi_startproc
  pushq %rbp
  .cfi_def_cfa_offset 16
  .cfi_offset %rbp, -16
  pushq %rbx
  .cfi_def_cfa_offset 24
  .cfi_offset %rbx, -24
  movl $11, %ecx
  movq %rbx, %rax
  movl $5, %edx
  popq %rbx
  .cfi_def_cfa_offset 16
  popq %rbp
  .cfi_def_cfa_offset 8
  retq
  .cfi_endproc
  .size nofp1, .-nofp1

  .globl nofp2
  .type nofp2, @function
nofp2:
  .cfi_startproc
  pushq %rbp
  .cfi_def_cfa_offset 16
  .cfi_offset %rbp, -16
  pushq %rbx
  .cfi_def_cfa_offset 24
  .cfi_offset %rbx, -24
  movl $12, %ecx
  movq %rbx, %rax
  movl $5, %edx
  popq %rbx
  .cfi_def_cfa_offset 16
  popq %rbp
  .cfi_def_cfa_offset 8
  retq
  .cfi_endproc
  .size nofp2, .-nofp2

  .globl callee
  .type callee, @function
callee:
  retq
  .size callee, .-callee

  .data
value:
  .quad 42
