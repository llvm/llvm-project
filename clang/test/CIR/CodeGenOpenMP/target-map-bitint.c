// REQUIRES: amdgpu-registered-target
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp \
// RUN:   -fopenmp-targets=amdgcn-amd-amdhsa -fclangir -emit-llvm %s -o - \
// RUN:   | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp \
// RUN:   -fopenmp-targets=amdgcn-amd-amdhsa -emit-llvm %s -o - \
// RUN:   | FileCheck %s

// Wide _BitInt values use byte-array storage when the LLVM integer's
// allocation size would exceed the C object's size. Map the storage size,
// including for arrays whose elements have this representation.
_Static_assert(sizeof(unsigned _BitInt(129)) == 24, "storage size");
_Static_assert(sizeof(unsigned _BitInt(257)) == 40, "storage size");

// CHECK-DAG: @{{.*}} = private unnamed_addr constant [3 x i64] [i64 24, i64 40, i64 0]
// CHECK-DAG: @{{.*}} = private unnamed_addr constant [2 x i64] [i64 48, i64 0]

// CHECK-LABEL: define{{.*}} @map_wide_scalars(
// CHECK: alloca [24 x i8]
// CHECK: alloca [40 x i8]
// CHECK: call i32 @__tgt_target_kernel
void map_wide_scalars(void) {
  unsigned _BitInt(129) x = 1;
  unsigned _BitInt(257) y = 2;
#pragma omp target map(tofrom: x, y)
  {
    x += 1;
    y += 1;
  }
}

// CHECK-LABEL: define{{.*}} @map_wide_array(
// CHECK: alloca [2 x [24 x i8]]
// CHECK: call i32 @__tgt_target_kernel
void map_wide_array(void) {
  unsigned _BitInt(129) values[2];
#pragma omp target map(from: values)
  {
    values[0] = 1;
    values[1] = 2;
  }
}
