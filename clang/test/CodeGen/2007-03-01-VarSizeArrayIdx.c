// RUN: %clang_cc1 %s -O3 -emit-llvm -o - | FileCheck %s

// CHECK-LABEL: @foo(
// CHECK: [[MUL:%.*]] = mul nsw i{{32|64}}
// CHECK-NEXT: getelementptr inbounds [4 x i8], ptr %A, i{{32|64}} [[MUL]]

// PR1233

float foo(int w, float A[][w], int g, int h) {
  return A[g][0];
}

