// RUN: %clang_cc1 -Wno-int-conversion -triple x86_64-linux -emit-llvm -o - %s | FileCheck %s

// With the int-conversion error disabled, the integer argument is converted to
// the 'const void *' parameter like any other argument, so CodeGen sees a
// pointer (GH110914).

// CHECK-LABEL: define {{.*}} @test(
// CHECK:         [[CONV:%.*]] = sext i32 %{{.*}} to i64
// CHECK-NEXT:    [[PTR:%.*]] = inttoptr i64 [[CONV]] to ptr
// CHECK-NEXT:    call void @llvm.assume(i1 true) [ "align"(ptr [[PTR]], i64 32) ]
int test(int *a, int b) {
  a = (int *)__builtin_assume_aligned(b, 32);
  return a[0];
}
