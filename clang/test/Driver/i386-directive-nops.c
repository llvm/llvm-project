// REQUIRES: x86-registered-target
// RUN: mkdir -p %t.dir
// RUN: %clang --target=i386-unknown-linux-gnu -save-temps=obj -c %s -o %t.dir/saved.o
// RUN: llvm-objdump -d %t.dir/saved.o | FileCheck %s

// CHECK-LABEL: <test_i386_nops_directive>:
// CHECK: 0f 1f 40 00                   nopl    (%eax)
// CHECK: 90                            nop
// CHECK: 90                            nop
// CHECK: 90                            nop
// CHECK: 90                            nop

void test_i386_nops_directive(void) {
  asm volatile(".nops 4");
  asm volatile(".nops 4, 1");
}
