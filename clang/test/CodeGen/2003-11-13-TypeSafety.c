// RUN: %clang_cc1  %s -emit-llvm -o - | FileCheck %s

// CHECK-LABEL: @test(
// CHECK: getelementptr inbounds [4 x i8], ptr %{{.*}}, i{{32|64}} %{{.*}}

int *test(int *X, int Y) {
  return X + Y;
}
