// RUN: %clang_cc1 -triple riscv64-none-linux-gnu \
// RUN:   -target-feature +f -target-feature +d -target-feature +zve64d \
// RUN:   -target-feature +zvl128b \
// RUN:   -O1 -disable-llvm-passes -emit-llvm -o - %s | FileCheck %s

// REQUIRES: riscv-registered-target

// riscv_rvv_vector_bits works without -mrvv-vector-bits=, using the Zvl*b VLEN.
// No VLEN is fixed, so every typedef implies riscv_vls_cc.

#include <riscv_vector.h>

typedef vint32m1_t  m1_128 __attribute__((riscv_rvv_vector_bits(128))); // ABI=128
typedef vint32m1_t  m1_64  __attribute__((riscv_rvv_vector_bits(64)));  // ABI=64
typedef vint32m2_t  m2_256 __attribute__((riscv_rvv_vector_bits(256))); // ABI=128
typedef vint32mf2_t mf2_32 __attribute__((riscv_rvv_vector_bits(32)));  // ABI=64

// CHECK-LABEL: define dso_local riscv_vls_cc(128) {{.*}} @f_m1_128
m1_128 f_m1_128(m1_128 x) { return x; }

// CHECK-LABEL: define dso_local riscv_vls_cc(128) {{.*}} @f_mix_128
m1_128 f_mix_128(m1_128 a, m2_256 b) { (void)b; return a; }

// CHECK-LABEL: define dso_local riscv_vls_cc(64) {{.*}} @f_mix_64
m1_64 f_mix_64(m1_64 a, mf2_32 b) { (void)b; return a; }

// CHECK-LABEL: define dso_local riscv_vls_cc(64) <vscale x 2 x i32> @widen
// CHECK: [[V:%.*]] = call <vscale x 2 x i32> @llvm.vector.insert.nxv2i32.v2i32(<vscale x 2 x i32> poison
// CHECK: ret <vscale x 2 x i32> [[V]]
vint32m1_t widen(m1_64 x) { return x; }

// CHECK-LABEL: define dso_local riscv_vls_cc(64) <vscale x 2 x i32> @narrow
// CHECK: call <2 x i32> @llvm.vector.extract.v2i32.nxv2i32(
// CHECK: [[V:%.*]] = call <vscale x 2 x i32> @llvm.vector.insert.nxv2i32.v2i32(<vscale x 2 x i32> poison
// CHECK: ret <vscale x 2 x i32> [[V]]
m1_64 narrow(vint32m1_t x) { return x; }

// CHECK-LABEL: define dso_local {{.*}}i32 @plain
// CHECK-NOT:   riscv_vls_cc
int plain(int x) { return x + 1; }
