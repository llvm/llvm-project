// RUN: %clang_cc1 -fopenacc -triple x86_64-linux-gnu -Wno-openacc-self-if-potential-conflict -emit-cir -fclangir %s -o - | FileCheck %s

// The stride of a bound in the OpenACC dialect is the number of elements in
// the dimensions inside it, so the stride of an outer dimension of an array is
// the size of a row. The bounds go from the innermost dimension to the
// outermost one. This tests the stride of the bounds for different array
// types and sections.

void constant_sizes() {
  // CHECK: cir.func{{.*}} @constant_sizes()
  float a[4][8];
  double b[3][4][8];

#pragma acc enter data copyin(a[1:2][0:8])
  // CHECK: acc.bounds {{.*}} stride(%c1_i64{{[_0-9]*}} : i64)
  // CHECK: acc.bounds {{.*}} stride(%c8_i64{{[_0-9]*}} : i64)

#pragma acc enter data copyin(b[1:2][0:4][0:8])
  // CHECK: acc.bounds {{.*}} stride(%c1_i64{{[_0-9]*}} : i64)
  // CHECK: acc.bounds {{.*}} stride(%c8_i64{{[_0-9]*}} : i64)
  // CHECK: acc.bounds {{.*}} stride(%c32_i64{{[_0-9]*}} : i64)

  // An element selected by a subscript is a dimension of its own.
#pragma acc enter data copyin(a[1][2:3])
  // CHECK: acc.bounds {{.*}} stride(%c1_i64{{[_0-9]*}} : i64)
  // CHECK: acc.bounds {{.*}} stride(%c8_i64{{[_0-9]*}} : i64)

#pragma acc enter data copyin(b[1][2][3])
  // CHECK: acc.bounds {{.*}} stride(%c1_i64{{[_0-9]*}} : i64)
  // CHECK: acc.bounds {{.*}} stride(%c8_i64{{[_0-9]*}} : i64)
  // CHECK: acc.bounds {{.*}} stride(%c32_i64{{[_0-9]*}} : i64)
}

void pointer_to_rows(float (*rows)[8]) {
  // CHECK: cir.func{{.*}} @pointer_to_rows(
#pragma acc enter data copyin(rows[1:2][0:8])
  // CHECK: acc.bounds {{.*}} stride(%c1_i64{{[_0-9]*}} : i64)
  // CHECK: acc.bounds {{.*}} stride(%c8_i64{{[_0-9]*}} : i64)
}

void pointer_to_pointers(float **rows) {
  // CHECK: cir.func{{.*}} @pointer_to_pointers(
#pragma acc enter data copyin(rows[1:2][0:8])
  // CHECK: acc.bounds {{.*}} stride(%c1_i64{{[_0-9]*}} : i64)
  // CHECK: acc.bounds {{.*}} stride(%c1_i64{{[_0-9]*}} : i64)
}

// A section without a length takes the size of the dimension.
void implicit_length() {
  // CHECK: cir.func{{.*}} @implicit_length()
  float a[4][8];
#pragma acc enter data copyin(a[1:2][:])
  // CHECK: acc.bounds {{.*}} stride(%c1_i64{{[_0-9]*}} : i64)
  // CHECK: acc.bounds {{.*}} stride(%c8_i64{{[_0-9]*}} : i64)
}

// A variable length dimension has no constant size: it gives no stride to the
// dimensions outside it, but does not prevent one for the dimensions inside it.
void variable_length(int n, int m, float param[n][m]) {
  // CHECK: cir.func{{.*}} @variable_length(
  float outer[n][8];
  float inner[4][n];
  float both[n][m];
#pragma acc enter data copyin(outer[1:2][0:8])
  // The variable length dimension is outermost, so the stride is constant.
  // CHECK: acc.bounds {{.*}} stride(%c1_i64{{[_0-9]*}} : i64)
  // CHECK: acc.bounds {{.*}} stride(%c8_i64{{[_0-9]*}} : i64)
#pragma acc enter data copyin(inner[1:2][0:4])
  // The stride is the runtime size of the inner dimension.
  // CHECK: acc.bounds {{.*}} stride(%c1_i64{{[_0-9]*}} : i64)
  // CHECK: %[[STRIDE_N:.*]] = cir.builtin_int_cast {{.*}} : !u64i -> i64
  // CHECK: acc.bounds {{.*}} stride(%[[STRIDE_N]] : i64)
#pragma acc enter data copyin(both[1:2][0:m])
  // CHECK: acc.bounds {{.*}} stride(%c1_i64{{[_0-9]*}} : i64)
  // CHECK: %[[STRIDE_M:.*]] = cir.builtin_int_cast {{.*}} : !u64i -> i64
  // CHECK: acc.bounds {{.*}} stride(%[[STRIDE_M]] : i64)
#pragma acc enter data copyin(param[1:2][0:m])
  // CHECK: acc.bounds {{.*}} stride(%c1_i64{{[_0-9]*}} : i64)
  // CHECK: acc.bounds {{.*}} stride(%{{.*}} : i64)
}

void mixed_variable_length(int n) {
  // CHECK: cir.func{{.*}} @mixed_variable_length(
  float y[3][4][n];
#pragma acc enter data copyin(y[1:2][0:4][0:n])
  // The stride of a dimension is the product of the constant and the runtime
  // sizes of the dimensions inside it.
  // CHECK: acc.bounds {{.*}} stride(%c1_i64{{[_0-9]*}} : i64)
  // CHECK: %[[STRIDE_N:.*]] = cir.builtin_int_cast {{.*}} : !u64i -> i64
  // CHECK: acc.bounds {{.*}} stride(%[[STRIDE_N]] : i64)
  // CHECK: %[[PRODUCT:.*]] = cir.mul nuw {{.*}} : !u64i
  // CHECK: %[[STRIDE_4N:.*]] = cir.builtin_int_cast %[[PRODUCT]] : !u64i -> i64
  // CHECK: acc.bounds {{.*}} stride(%[[STRIDE_4N]] : i64)
}

void array_of_pointers() {
  // CHECK: cir.func{{.*}} @array_of_pointers(
  float *a[4][8];
#pragma acc enter data copyin(a[1:2][1:2][0:3])
  // An element of the innermost dimensions is a pointer, one element.
  // CHECK: acc.bounds {{.*}} stride(%c1_i64{{[_0-9]*}} : i64)
  // CHECK: acc.bounds {{.*}} stride(%c1_i64{{[_0-9]*}} : i64)
  // CHECK: acc.bounds {{.*}} stride(%c8_i64{{[_0-9]*}} : i64)
}
