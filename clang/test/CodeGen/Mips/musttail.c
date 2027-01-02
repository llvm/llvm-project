// RUN: %clang_cc1 %s -triple mipsel-unknown-linux-gnu -emit-llvm -o - \
// RUN:   | FileCheck %s
// RUN: %clang_cc1 %s -triple mips64el-unknown-linux-gnuabi64 \
// RUN:   -mrelocation-model static -emit-llvm -o - | FileCheck %s
// RUN: %clang_cc1 %s -triple mips64el-unknown-linux-gnuabi64 -emit-llvm -o - \
// RUN:   | FileCheck %s
// RUN: %clang_cc1 %s -triple mips64el-unknown-linux-gnuabin32 -emit-llvm -o - \
// RUN:   | FileCheck %s
// RUN: not %clang_cc1 %s -triple mipsel-unknown-linux-gnu -target-feature +mips16 \
// RUN:   -emit-llvm -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-MIPS16

// Local, external and weak functions can be tail called with every ABI, in
// PIC and non-PIC code. MIPS16 does not support tail calls.

// CHECK-MIPS16: error: 'musttail' attribute for this call is impossible because the MIPS16 ABI does not support tail calls

static int local(int x) { return x; }

// CHECK-LABEL: @call_local(
// CHECK: musttail call {{.*}}@local(
int call_local(int x) {
  [[clang::musttail]] return local(x);
}

extern int external(int x);

// CHECK-LABEL: @call_external(
// CHECK: musttail call {{.*}}@external(
int call_external(int x) {
  [[clang::musttail]] return external(x);
}

__attribute__((weak)) int weak_func(int x) { return x; }

// CHECK-LABEL: @call_weak(
// CHECK: musttail call {{.*}}@weak_func(
int call_weak(int x) {
  [[clang::musttail]] return weak_func(x);
}
