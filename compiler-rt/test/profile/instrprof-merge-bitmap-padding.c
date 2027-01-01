// Check that online profile merging (%m) finds the value profile data when
// the bitmap section is not a multiple of 8 bytes, i.e. when the raw profile
// contains padding after the bitmap bytes.

// RUN: %clang_profgen -O0 -fcoverage-mapping -fcoverage-mcdc -mllvm -enable-value-profiling -o %t %s
// RUN: rm -rf %t.profdir
// RUN: env LLVM_PROFILE_FILE=%t.profdir/default_%m.profraw %run %t
// RUN: env LLVM_PROFILE_FILE=%t.profdir/default_%m.profraw %run %t
// RUN: env LLVM_PROFILE_FILE=%t.profdir/default_%m.profraw %run %t
// RUN: llvm-profdata show --all-functions --counts --ic-targets %t.profdir/default_*.profraw | FileCheck %s

// CHECK-LABEL: main:
// CHECK: Function count: 3
// CHECK: Indirect Call Site Count: 1
// CHECK: Block counts: [12]

int add(int a, int b) { return a + b; }

int (*volatile fp)(int, int) = add;

int decide(int a, int b) { return a && b; }

int main(void) {
  volatile int s = 0;
  for (int i = 0; i < 4; i++)
    s += fp(i, decide(i & 1, i & 2));
  return 0;
}
