// REQUIRES: aarch64-registered-target

// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -O3 \
// RUN:   -emit-llvm -o - %s \
// RUN:   -mllvm -vector-library=LIBMVEC \
// RUN:   | FileCheck %s --check-prefix=LIBMVEC

// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -O3 \
// RUN:   -emit-llvm -o - %s \
// RUN:   | FileCheck %s --check-prefix=NONE

// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -O3 \
// RUN:   -fveclib=libmvec -emit-llvm -o - %s \
// RUN:   | FileCheck %s --check-prefix=LIBMVEC

// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -O3 \
// RUN:   -fveclib=libmvec -emit-llvm -o - %s \
// RUN:   -mllvm -vector-library=none \
// RUN:   | FileCheck %s --check-prefix=NONE

// LIBMVEC-LABEL: define{{.*}} @test_expf(
// LIBMVEC: call{{.*}} <4 x float> @_ZGVnN4v_expf(
// LIBMVEC: ret void

// NONE-LABEL: define{{.*}} @test_expf(
// NONE-NOT: @_ZGV
// NONE: ret void

void test_expf(float *__restrict dst,
               const float *__restrict src) {
#pragma clang loop vectorize_width(4) interleave_count(1)
  for (int i = 0; i < 1024; ++i)
    dst[i] = __builtin_expf(src[i]);
}
