// REQUIRES: x86-registered-target
// RUN: mkdir -p %t.dir
// RUN: %clang --target=x86_64-unknown-linux-gnu -save-temps=obj -c %s -o %t.dir/saved.o
// RUN: llvm-objdump -d %t.dir/saved.o | FileCheck %s

// CHECK-LABEL: <test_x86_64_directive_nops>:
// CHECK: 90                            nop
// CHECK: 90                            nop
// CHECK: 90                            nop
// CHECK: 90                            nop
// CHECK: 66 90                         nop
// CHECK: 66 90                         nop
// CHECK: 0f 1f 00                      nopl    (%rax)
// CHECK: 90                            nop
// CHECK: 0f 1f 40 00                   nopl    (%rax)
// CHECK: 0f 1f 40 00                   nopl    (%rax)
// CHECK: 0f 1f 40 00                   nopl    (%rax)

void test_x86_64_directive_nops(void) {
  asm volatile(".nops 4, 1");
  asm volatile(".nops 4, 2");
  asm volatile(".nops 4, 3");
  asm volatile(".nops 4, 4");
  asm volatile(".nops 4, 5");
  asm volatile(".nops 4");
}
