## Check that DeduBB keeps one copy of a shared ending that leaves the function
## (a tail call, a return or an indirect branch) and makes the other copies
## branch to it.

# RUN: llvm-mc -filetype=obj -triple aarch64-unknown-unknown %s -o %t.o
# RUN: ld.lld --emit-relocs -e _start %t.o -o %t.exe
# RUN: llvm-bolt %t.exe -o %t.bolt --dedubb | FileCheck %s --check-prefix=INFO
# RUN: llvm-objdump -d --no-show-raw-insn %t.bolt | FileCheck %s

## Four pairs fold: foo and bar, ret1 and ret2, ijmp1 and ijmp2, nofp1 and
## nofp2. The shared endings are 12, 12, 12 and 16 bytes, the branch that
## replaces each 4.
# INFO: BOLT-INFO: DeduBB: folded tail-call endings: 4, masters: 4, bytes saved: ~36

## foo keeps the ending. It is the master: of the two, it has the lower address.
# CHECK-LABEL: <foo>:
# CHECK-NEXT:    mov w19, #0x1
# CHECK-NEXT:    mov x0, x19
# CHECK-NEXT:    ldp x19, x20, [sp], #0x10
# CHECK-NEXT:    b {{.*}} <callee>

## bar branches to foo's copy of the ending.
# CHECK-LABEL: <bar>:
# CHECK-NEXT:    mov w19, #0x2
# CHECK-NEXT:    b {{.*}} <foo{{.*}}>

## baz shares only `b callee` with foo: 4 bytes, no smaller than the branch to
## a master, so it stays.
# CHECK-LABEL: <baz>:
# CHECK-NEXT:    mov w0, #0x3
# CHECK-NEXT:    b {{.*}} <callee>

## addr1 and addr2 end the same way, but adrp makes an address from the pc,
## which would be another address in the master: it stays, and the add after it
## names a symbol, so only `b callee` is shared, which is too small.
# CHECK-LABEL: <addr1>:
# CHECK-NEXT:    adrp x0,
# CHECK-NEXT:    add x0, x0,
# CHECK-NEXT:    b {{.*}} <callee>
# CHECK-LABEL: <addr2>:
# CHECK-NEXT:    adrp x0,
# CHECK-NEXT:    add x0, x0,
# CHECK-NEXT:    b {{.*}} <callee>

## An ending can also end in `ret`. ret1 keeps it, ret2 branches to it.
# CHECK-LABEL: <ret1>:
# CHECK-NEXT:    mov w2, #0x4
# CHECK-NEXT:    mov x1, x19
# CHECK-NEXT:    ldp x19, x20, [sp], #0x10
# CHECK-NEXT:    ret
# CHECK-LABEL: <ret2>:
# CHECK-NEXT:    mov w2, #0x5
# CHECK-NEXT:    b {{.*}} <ret1{{.*}}>

## Or in an indirect branch. ijmp1 keeps it, ijmp2 branches to it.
# CHECK-LABEL: <ijmp1>:
# CHECK-NEXT:    mov w2, #0x6
# CHECK-NEXT:    mov x0, x19
# CHECK-NEXT:    ldp x19, x20, [sp], #0x10
# CHECK-NEXT:    br x1
# CHECK-LABEL: <ijmp2>:
# CHECK-NEXT:    mov w2, #0x7
# CHECK-NEXT:    b {{.*}} <ijmp1{{.*}}>

## withfp keeps a frame pointer and nofp1 does not, so inside the same ending
## their unwind rules differ: the CFA is x29+32 in withfp and sp+32 in nofp1. An
## unwinder stopped in one of them would read the wrong rules for the other, so
## the ending stays in both. nofp1 and nofp2 have the same rules, and fold.
# CHECK-LABEL: <withfp>:
# CHECK-NEXT:    stp x29, x30, [sp, #-0x20]!
# CHECK-NEXT:    mov x29, sp
# CHECK-NEXT:    mov w2, #0x8
# CHECK-NEXT:    mov w1, #0x5
# CHECK-NEXT:    mov x0, x19
# CHECK-NEXT:    ldp x29, x30, [sp], #0x20
# CHECK-NEXT:    ret
# CHECK-LABEL: <nofp1>:
# CHECK-NEXT:    stp x29, x30, [sp, #-0x20]!
# CHECK-NEXT:    mov w2, #0x9
# CHECK-NEXT:    mov w1, #0x5
# CHECK-NEXT:    mov x0, x19
# CHECK-NEXT:    ldp x29, x30, [sp], #0x20
# CHECK-NEXT:    ret
# CHECK-LABEL: <nofp2>:
# CHECK-NEXT:    stp x29, x30, [sp, #-0x20]!
# CHECK-NEXT:    mov w2, #0xa
# CHECK-NEXT:    b {{.*}} <nofp1{{.*}}>

  .text
  .globl _start
  .type _start, %function
_start:
  bl foo
  bl bar
  bl baz
  bl addr1
  bl addr2
  bl ret1
  bl ret2
  bl ijmp1
  bl ijmp2
  bl withfp
  bl nofp1
  bl nofp2
  ret
  .size _start, .-_start

  .globl foo
  .type foo, %function
foo:
  mov w19, #1
  mov x0, x19
  ldp x19, x20, [sp], #16
  b callee
  .size foo, .-foo

  .globl bar
  .type bar, %function
bar:
  mov w19, #2
  mov x0, x19
  ldp x19, x20, [sp], #16
  b callee
  .size bar, .-bar

  .globl baz
  .type baz, %function
baz:
  mov w0, #3
  b callee
  .size baz, .-baz

  .globl addr1
  .type addr1, %function
addr1:
  adrp x0, value
  add x0, x0, :lo12:value
  b callee
  .size addr1, .-addr1

  .globl addr2
  .type addr2, %function
addr2:
  adrp x0, value
  add x0, x0, :lo12:value
  b callee
  .size addr2, .-addr2

  .globl ret1
  .type ret1, %function
ret1:
  mov w2, #4
  mov x1, x19
  ldp x19, x20, [sp], #16
  ret
  .size ret1, .-ret1

  .globl ret2
  .type ret2, %function
ret2:
  mov w2, #5
  mov x1, x19
  ldp x19, x20, [sp], #16
  ret
  .size ret2, .-ret2

  .globl ijmp1
  .type ijmp1, %function
ijmp1:
  mov w2, #6
  mov x0, x19
  ldp x19, x20, [sp], #16
  br x1
  .size ijmp1, .-ijmp1

  .globl ijmp2
  .type ijmp2, %function
ijmp2:
  mov w2, #7
  mov x0, x19
  ldp x19, x20, [sp], #16
  br x1
  .size ijmp2, .-ijmp2

  .globl withfp
  .type withfp, %function
withfp:
  .cfi_startproc
  stp x29, x30, [sp, #-32]!
  .cfi_def_cfa_offset 32
  .cfi_offset w30, -24
  .cfi_offset w29, -32
  mov x29, sp
  .cfi_def_cfa w29, 32
  mov w2, #8
  mov w1, #5
  mov x0, x19
  ldp x29, x30, [sp], #32
  .cfi_def_cfa wsp, 0
  ret
  .cfi_endproc
  .size withfp, .-withfp

  .globl nofp1
  .type nofp1, %function
nofp1:
  .cfi_startproc
  stp x29, x30, [sp, #-32]!
  .cfi_def_cfa_offset 32
  .cfi_offset w30, -24
  .cfi_offset w29, -32
  mov w2, #9
  mov w1, #5
  mov x0, x19
  ldp x29, x30, [sp], #32
  .cfi_def_cfa_offset 0
  ret
  .cfi_endproc
  .size nofp1, .-nofp1

  .globl nofp2
  .type nofp2, %function
nofp2:
  .cfi_startproc
  stp x29, x30, [sp, #-32]!
  .cfi_def_cfa_offset 32
  .cfi_offset w30, -24
  .cfi_offset w29, -32
  mov w2, #10
  mov w1, #5
  mov x0, x19
  ldp x29, x30, [sp], #32
  .cfi_def_cfa_offset 0
  ret
  .cfi_endproc
  .size nofp2, .-nofp2

  .globl callee
  .type callee, %function
callee:
  ret
  .size callee, .-callee

  .data
value:
  .quad 42
