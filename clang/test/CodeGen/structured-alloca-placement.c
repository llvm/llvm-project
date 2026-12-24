// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -disable-llvm-passes -emit-llvm -fexperimental-logical-pointer -o - %s | FileCheck %s

// Ensure that structured allocas are placed in the entry block.

// CHECK-LABEL: define {{.*}} @branch_local(
// CHECK-NEXT: entry:
// CHECK-NEXT: call elementtype(i32) ptr @llvm.structured.alloca.p0()
// CHECK-NEXT: call elementtype(i8) ptr @llvm.structured.alloca.p0()
// CHECK-NEXT: call elementtype(i32) ptr @llvm.structured.alloca.p0()
// CHECK-NEXT: call elementtype(i32) ptr @llvm.structured.alloca.p0()
int branch_local(_Bool condition, int x) {
  if (condition) {
    int value = x + 1;
    return value;
  }
  return x;
}

// CHECK-LABEL: define {{.*}} @loop_break(
// CHECK-NEXT: entry:
// CHECK-NEXT: call elementtype(i32) ptr @llvm.structured.alloca.p0()
// CHECK-NEXT: call elementtype(i32) ptr @llvm.structured.alloca.p0()
// CHECK-NEXT: call elementtype(i32) ptr @llvm.structured.alloca.p0()
void loop_break(unsigned n) {
  for (unsigned i = 0; i < 4; ++i) {
    if (i == n)
      break;
  }
}

// CHECK-LABEL: define {{.*}} @unreachable_local(
// CHECK-NEXT: entry:
// CHECK-NEXT: call elementtype(i32) ptr @llvm.structured.alloca.p0()
// CHECK-NEXT: call elementtype(i32) ptr @llvm.structured.alloca.p0()
// CHECK-NEXT: call elementtype(i32) ptr @llvm.structured.alloca.p0()
// CHECK: ret i32 {{%.*}}
int unreachable_local(int x) {
  return x;
  int value = x + 1;
  return value;
}
