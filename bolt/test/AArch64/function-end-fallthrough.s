// Check that an implicit transfer across function symbols preserves LR.
// RUN: split-file %s %t.dir
// RUN: llvm-mc -triple=aarch64 -filetype=obj %t.dir/input.s -o %t.o
// RUN: ld.lld -q -e _start %t.o -o %t.exe
// RUN: llvm-bolt %t.exe -o %t.bolt --reorder-functions=user \
// RUN:   --function-order=%t.dir/order.txt --trap-old-code
// RUN: llvm-objdump -d --no-show-raw-insn %t.bolt | FileCheck %s

// The ABI scratch registers may be live across a fall-through. Do not
// redirect a branch to a skipped target through an ADRP/ADD/BR thunk.
// RUN: llvm-bolt %t.exe -o %t.skip.bolt --skip-funcs=target --relax-with-clusters
// RUN: llvm-objdump -d --no-show-raw-insn --disassemble-symbols=source \
// RUN:   %t.skip.bolt | FileCheck %s --check-prefix=SKIP
// SKIP-LABEL: <source>:
// SKIP:       mov x16,
// SKIP-NEXT:  b {{.*}} <target>

// CHECK-LABEL: <source>:
// CHECK:       mov x16,
// CHECK-NEXT:  b {{.*}} <target>
// CHECK-LABEL: <poison>:
// CHECK-LABEL: <target>:
// CHECK-LABEL: <halt>:
// CHECK-NEXT:  hlt
// CHECK-NOT:   brk
// CHECK-NOT:   b {{.*}} <after_halt>
// CHECK-LABEL: <after_halt>:
// CHECK-NEXT:  udf
// CHECK-NOT:   b {{.*}} <after_udf>
// CHECK-LABEL: <after_udf>:

// In non-relocation mode HLT is not reclaimable alignment padding.
// RUN: llvm-mc -triple=aarch64 -filetype=obj %t.dir/gap.s -o %t.gap.o
// RUN: ld.lld -e _start %t.gap.o -o %t.gap
// RUN: llvm-bolt %t.gap -o %t.gap.bolt --relocs=0 --lite=0
// RUN: llvm-objdump -d --no-show-raw-insn %t.gap.bolt | FileCheck %s --check-prefix=GAP
// GAP-LABEL: <source>:
// GAP-NEXT:  mov w0,
// GAP-NEXT:  hlt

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
  mov x16, #37
.size source, .-source
  nop

.globl target
.type target, %function
target:
  sub x0, x16, #37
  ret
.size target, .-target

.globl poison
.type poison, %function
poison:
  mov w0, #1
  ret
.size poison, .-poison

// Trap padding after HLT must not create a continuation.
.globl halt
.type halt, %function
halt:
  hlt #0
.size halt, .-halt
  brk #0

.globl after_halt
.type after_halt, %function
after_halt:
  udf #1
.size after_halt, .-after_halt

.globl after_udf
.type after_udf, %function
after_udf:
  ret
.size after_udf, .-after_udf

//--- order.txt
_start
source
poison
target
halt
after_halt
after_udf

//--- gap.s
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
  hlt #0

.globl target
.type target, %function
target:
  mov w0, #1
  ret
.size target, .-target
