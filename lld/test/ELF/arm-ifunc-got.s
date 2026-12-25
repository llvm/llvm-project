// REQUIRES: arm
/// R_ARM_GOT_BREL is relative to .got. If the symbol is a non-preemptible
/// ifunc, create a .got entry with the address of its PLT entry.

// RUN: llvm-mc -filetype=obj -triple=armv7a-none-linux-gnueabi %s -o %t.o
// RUN: ld.lld -pie %t.o -o %t
// RUN: llvm-readobj -r %t | FileCheck %s --check-prefix=REL
// RUN: llvm-readelf -s -x .text -x .got %t | FileCheck %s

// REL:      .rel.dyn {
// REL-NEXT:   0x201E8 R_ARM_RELATIVE -
// REL-NEXT:   0x201EC R_ARM_IRELATIVE -
// REL-NEXT: }

// CHECK: 00010170 0 FUNC GLOBAL DEFAULT {{.*}} func

/// func(GOT) is 0. .got[0] is the address of the PLT entry.
// CHECK:      Hex dump of section '.text':
// CHECK-NEXT: 0x00010160 1eff2fe1 00000000
// CHECK:      Hex dump of section '.got':
// CHECK-NEXT: 0x000201e8 70010100 60010100

.globl func
.type func, %gnu_indirect_function
func:
  bx lr

.globl _start
_start:
  .word func(GOT)
