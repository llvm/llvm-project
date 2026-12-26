// RUN: %clang_cc1 -triple riscv64-none-linux-gnu \
// RUN:   -target-feature +f -target-feature +d -target-feature +zve64d \
// RUN:   -target-feature +zvl128b \
// RUN:   -O1 -disable-llvm-passes -emit-llvm -o - %s | FileCheck %s

// REQUIRES: riscv-registered-target

// riscv_rvv_vector_bits works without -mrvv-vector-bits=, using the Zvl*b VLEN.

#include <riscv_vector.h>

typedef vint32m1_t m1_64 __attribute__((riscv_rvv_vector_bits(64)));

// CHECK-LABEL: define dso_local {{.*}}<vscale x 2 x i32> @widen
// CHECK: [[V:%.*]] = call <vscale x 2 x i32> @llvm.vector.insert.nxv2i32.v2i32(<vscale x 2 x i32> poison
// CHECK: ret <vscale x 2 x i32> [[V]]
vint32m1_t widen(m1_64 x) { return x; }

// CHECK-LABEL: define dso_local {{.*}}<vscale x 2 x i32> @narrow
// CHECK: call <2 x i32> @llvm.vector.extract.v2i32.nxv2i32(
// CHECK: [[V:%.*]] = call <vscale x 2 x i32> @llvm.vector.insert.nxv2i32.v2i32(<vscale x 2 x i32> poison
// CHECK: ret <vscale x 2 x i32> [[V]]
m1_64 narrow(vint32m1_t x) { return x; }
