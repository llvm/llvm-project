// RUN: %clang_cc1 -triple mips-unknown-linux-gnu -target-feature +mips16 \
// RUN:   -emit-llvm %s -o - | FileCheck %s

// Like GCC, MIPS16 code only has two EH data registers, $4 and $5.

void test_eh_return_data_regno(void) {
  volatile int res;
  res = __builtin_eh_return_data_regno(0);  // CHECK: store volatile i32 4
  res = __builtin_eh_return_data_regno(1);  // CHECK: store volatile i32 5
  res = __builtin_eh_return_data_regno(2);  // CHECK: store volatile i32 -1
}
