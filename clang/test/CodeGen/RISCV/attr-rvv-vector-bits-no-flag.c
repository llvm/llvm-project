// Verify that riscv_rvv_vector_bits typedefs work without -mrvv-vector-bits=,
// using only the ISA's Zvl*b extension as the lower bound. The implied
// riscv_vls_cc and fixed<->scalable conversion IR landmarks must be present.

// zvl128b, no -mrvv-vector-bits=:
// RUN: %clang_cc1 -triple riscv64-none-linux-gnu \
// RUN:   -target-feature +f -target-feature +d -target-feature +zve64d \
// RUN:   -target-feature +zvl128b \
// RUN:   -O1 -emit-llvm -o - %s | FileCheck %s

// The fixed<->scalable conversions fold away at -O1 now that both sides use
// the same LMUL, so check the landmarks on unoptimized IR.
// RUN: %clang_cc1 -triple riscv64-none-linux-gnu \
// RUN:   -target-feature +f -target-feature +d -target-feature +zve64d \
// RUN:   -target-feature +zvl128b \
// RUN:   -O1 -disable-llvm-passes -emit-llvm -o - %s \
// RUN:   | FileCheck %s --check-prefix=RAW

// REQUIRES: riscv-registered-target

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

// Fixed -> scalable conversion uses insert into poison. m1_64 keeps LMUL 1, so
// the ABI type already matches vint32m1_t and the conversion folds away.
// RAW-LABEL: define dso_local riscv_vls_cc(64) <vscale x 2 x i32> @widen
// RAW: call <vscale x 2 x i32> @llvm.vector.insert.nxv2i32.v2i32(<vscale x 2 x i32> poison
// CHECK-LABEL: define dso_local riscv_vls_cc(64) {{.*}}<vscale x 2 x i32> @widen
// CHECK-NEXT: entry:
// CHECK-NEXT: ret <vscale x 2 x i32> %x.coerce
vint32m1_t widen(m1_64 x) { return x; }

// Scalable -> fixed conversion uses extract.
// RAW-LABEL: define dso_local riscv_vls_cc(64) <vscale x 2 x i32> @narrow
// RAW: call <2 x i32> @llvm.vector.extract.v2i32.nxv2i32(
// CHECK-LABEL: define dso_local riscv_vls_cc(64) {{.*}}<vscale x 2 x i32> @narrow
// CHECK-NEXT: entry:
// CHECK-NEXT: ret <vscale x 2 x i32> %x
m1_64 narrow(vint32m1_t x) { return x; }

// CHECK-LABEL: define dso_local {{.*}}i32 @plain
// CHECK-NOT:   riscv_vls_cc
int plain(int x) { return x + 1; }
