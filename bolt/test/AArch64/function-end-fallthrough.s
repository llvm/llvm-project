// Check that an implicit transfer across function symbols preserves LR.
// RUN: split-file %s %t.dir
// RUN: llvm-mc -triple=aarch64 -filetype=obj %t.dir/input.s -o %t.o
// RUN: ld.lld -q -e _start %t.o -o %t.exe
// RUN: llvm-bolt %t.exe -o %t.bolt --reorder-functions=user \
// RUN:   --function-order=%t.dir/order.txt --trap-old-code
// RUN: llvm-objdump -d --no-show-raw-insn %t.bolt | FileCheck %s

// CHECK-LABEL: <source>:
// CHECK:       mov w0,
// CHECK-NEXT:  b {{.*}} <target>
// CHECK-LABEL: <poison>:
// CHECK-LABEL: <target>:

//--- input.s
.text
.globl _start
.type _start, %function
_start:
  bl source
  mov x8, #93
  svc #0
  b .
.size _start, .-_start

.globl source
.type source, %function
source:
  mov w0, #0
.size source, .-source
  nop

.globl target
.type target, %function
target:
  ret
.size target, .-target

.globl poison
.type poison, %function
poison:
  mov w0, #1
  ret
.size poison, .-poison

//--- order.txt
_start
source
poison
target
