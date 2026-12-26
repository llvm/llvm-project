// RUN: %clang -emit-llvm -S -o - %s | FileCheck %s
// RUN: %clang -Xclang -disable-llvm-passes -emit-llvm -S -o - %s | FileCheck --check-prefix=NOPASSES %s

// CHECK-NOT: @f0
// CHECK-LABEL: @f1(
// CHECK-NOT: call{{ }}
// CHECK: ret i32 1
// CHECK-LABEL: @f3(
// CHECK-NOT: call{{ }}
// CHECK: ret i32 7
// CHECK-NOT: @f0

// NOPASSES-LABEL: @f1(
// NOPASSES: call {{.*}}i32 @f0()
// NOPASSES-LABEL: @f3(
// NOPASSES: call {{.*}}i32 @f2()
// NOPASSES: define internal {{.*}}i32 @f0()
// NOPASSES-NOT: @f0

//static int f0() { 
static int __attribute__((always_inline)) f0() { 
  return 1;
}

int f1() {
  return f0();
}

// PR4372
inline int f2() __attribute__((always_inline));
int f2() { return 7; }
int f3(void) { return f2(); }

