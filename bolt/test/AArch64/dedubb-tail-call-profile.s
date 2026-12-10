## Check how DeduBB uses the profile for shared endings that leave the function:
## the copy that ran more often keeps the ending, and with --dedubb-cold-only a
## block that ran is not folded.

# RUN: llvm-mc -filetype=obj -triple aarch64-unknown-unknown %s -o %t.o
# RUN: link_fdata %s %t.o %t.fdata
# RUN: ld.lld --emit-relocs -e _start %t.o -o %t.exe
# RUN: llvm-bolt %t.exe -o %t.bolt --data %t.fdata --lite=0 --dedubb \
# RUN:   | FileCheck %s --check-prefix=INFO
# RUN: llvm-objdump -d --no-show-raw-insn %t.bolt | FileCheck %s
# RUN: llvm-bolt %t.exe -o %t.cold --data %t.fdata --lite=0 --dedubb \
# RUN:   --dedubb-cold-only | FileCheck %s --check-prefix=INFO-COLD
# RUN: llvm-objdump -d --no-show-raw-insn %t.cold | FileCheck %s \
# RUN:   --check-prefix=COLD

## Both hot1 and hot2 ran, hot2 more often.
# FDATA: 0 [unknown] 0 1 hot1 0 0 10
# FDATA: 0 [unknown] 0 1 hot2 0 0 100

## Both pairs fold. The pairs tail-call different functions, so they share
## nothing and each has its own master. Each shared ending is 12 bytes, the
## branch that replaces it 4.
# INFO: BOLT-INFO: DeduBB: folded tail-call endings: 2, masters: 2, bytes saved: ~16

## hot2 ran more often, so it keeps the ending even though hot1 comes first,
## and hot1 branches to it.
# CHECK-LABEL: <hot1>:
# CHECK-NEXT:    mov w19, #0x1
# CHECK-NEXT:    b {{.*}} <hot2{{.*}}>
# CHECK-LABEL: <hot2>:
# CHECK-NEXT:    mov w19, #0x2
# CHECK-NEXT:    mov x0, x19
# CHECK-NEXT:    ldp x19, x20, [sp], #0x10
# CHECK-NEXT:    b {{.*}} <callee>

## Neither cold1 nor cold2 ran: the lower address keeps the ending.
# CHECK-LABEL: <cold1>:
# CHECK-NEXT:    mov w19, #0x3
# CHECK-NEXT:    mov x0, x19
# CHECK-NEXT:    ldp x19, x20, [sp], #0x10
# CHECK-NEXT:    b {{.*}} <callee2>
# CHECK-LABEL: <cold2>:
# CHECK-NEXT:    mov w19, #0x4
# CHECK-NEXT:    b {{.*}} <cold1{{.*}}>

## With --dedubb-cold-only, hot1 and hot2 both ran, so both are left alone.
## cold1 and cold2 still fold.
# INFO-COLD: BOLT-INFO: DeduBB: folded tail-call endings: 1, masters: 1, bytes saved: ~8
# COLD-LABEL: <hot1>:
# COLD-NEXT:    mov w19, #0x1
# COLD-NEXT:    mov x0, x19
# COLD-NEXT:    ldp x19, x20, [sp], #0x10
# COLD-NEXT:    b {{.*}} <callee>
# COLD-LABEL: <hot2>:
# COLD-NEXT:    mov w19, #0x2
# COLD-NEXT:    mov x0, x19
# COLD-NEXT:    ldp x19, x20, [sp], #0x10
# COLD-NEXT:    b {{.*}} <callee>
# COLD-LABEL: <cold1>:
# COLD-NEXT:    mov w19, #0x3
# COLD-NEXT:    mov x0, x19
# COLD-NEXT:    ldp x19, x20, [sp], #0x10
# COLD-NEXT:    b {{.*}} <callee2>
# COLD-LABEL: <cold2>:
# COLD-NEXT:    mov w19, #0x4
# COLD-NEXT:    b {{.*}} <cold1{{.*}}>

  .text
  .globl _start
  .type _start, %function
_start:
  bl hot1
  bl hot2
  bl cold1
  bl cold2
  ret
  .size _start, .-_start

  .globl hot1
  .type hot1, %function
hot1:
  mov w19, #1
  mov x0, x19
  ldp x19, x20, [sp], #16
  b callee
  .size hot1, .-hot1

  .globl hot2
  .type hot2, %function
hot2:
  mov w19, #2
  mov x0, x19
  ldp x19, x20, [sp], #16
  b callee
  .size hot2, .-hot2

  .globl cold1
  .type cold1, %function
cold1:
  mov w19, #3
  mov x0, x19
  ldp x19, x20, [sp], #16
  b callee2
  .size cold1, .-cold1

  .globl cold2
  .type cold2, %function
cold2:
  mov w19, #4
  mov x0, x19
  ldp x19, x20, [sp], #16
  b callee2
  .size cold2, .-cold2

  .globl callee
  .type callee, %function
callee:
  ret
  .size callee, .-callee

  .globl callee2
  .type callee2, %function
callee2:
  ret
  .size callee2, .-callee2
