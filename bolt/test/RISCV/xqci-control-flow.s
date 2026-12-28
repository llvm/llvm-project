// Verify that BOLT recognizes, symbolises, and rewrites Xqci control flow.

// RUN: llvm-mc -triple=riscv32 -mattr=+xqcibi,+xqcilb -filetype=obj -o %t.o %s
// RUN: ld.lld -e _start -q -o %t.exe %t.o
// RUN: llvm-bolt --print-cfg --print-fix-riscv-calls --print-only=_start --print-only=tail \
// RUN:     -o %t.bolt %t.exe | FileCheck %s
// RUN: llvm-objdump -dr --mattr=+xqcibi,+xqcilb %t.bolt | FileCheck --check-prefix=OBJDUMP %s

  .option exact
  .attribute arch, "rv32i2p1_zca1p0_xqcibi0p2_xqcilb0p2"
  .text
  .reloc 0, R_RISCV_NONE

  .globl _start
  .type _start, @function
_start:
// CHECK-LABEL: Binary Function "_start" after building cfg {
// CHECK:       qc.beqi a0, 0x1, .Ltmp{{[0-9]+}}
// CHECK:       qc.e.bgeui a1, 0x1f, .Ltmp{{[0-9]+}}
// CHECK:       qc.e.jal {{.*}}callee
// CHECK-LABEL: Binary Function "tail" after building cfg {
// CHECK:       qc.e.j {{.*}}callee{{.*}}TAILCALL
  qc.beqi a0, 1, .Lshort
  qc.e.bgeui a1, 31, .Llong
  qc.e.jal callee
.Lshort:
  qc.e.j .Lexit
.Llong:
  qc.blti a2, -1, .Lexit
.Lexit:
  ret
  .size _start, .-_start

  .globl tail
  .type tail, @function
tail:
  qc.e.j callee
  .size tail, .-tail

  .type callee, @function
callee:
  ret
  .size callee, .-callee

// CHECK-LABEL: Binary Function "_start" after fix-riscv-calls {
// CHECK:       call {{.*}}callee
// CHECK-LABEL: Binary Function "tail" after fix-riscv-calls {
// CHECK:       tail {{.*}}callee

// OBJDUMP-LABEL: <_start>:
// OBJDUMP:       qc.beqi
// OBJDUMP:       qc.e.bgeui
// OBJDUMP:       jal {{.*}}<callee>
// OBJDUMP-LABEL: <tail>:
// OBJDUMP:       j {{.*}}<callee>
