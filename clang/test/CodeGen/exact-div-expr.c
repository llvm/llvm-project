// RUN: %clang_cc1 -emit-llvm %s -o - -O1 | FileCheck %s

// CHECK-LABEL: @test(
// CHECK-NEXT: entry:
// CHECK-NEXT: ptrtoaddr ptr %A to
// CHECK-NEXT: ptrtoaddr ptr %B to
// CHECK-NEXT: [[SUB:%.*]] = sub i{{32|64}}
// CHECK-NEXT: ashr exact i{{32|64}} [[SUB]], 2

long long test(int *A, int *B) {
  return A-B;
}
