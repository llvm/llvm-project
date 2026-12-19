// A riscv_rvv_vector_bits typedef implies riscv_vls_cc(ABI_VLEN), with
// ABI_VLEN = N / LMUL, or lanes * R for a mask. At the fixed VLEN (128) the
// standard calling convention is kept.

// RUN: %clang_cc1 -triple riscv64-none-linux-gnu \
// RUN:   -target-feature +f -target-feature +d -target-feature +zve64d \
// RUN:   -mvscale-min=2 -mvscale-max=2 \
// RUN:   -O1 -emit-llvm -o - %s | FileCheck %s

// REQUIRES: riscv-registered-target

#include <riscv_vector.h>

typedef vint32m1_t  m1_128  __attribute__((riscv_rvv_vector_bits(128))); // ABI=128
typedef vint32m1_t  m1_64   __attribute__((riscv_rvv_vector_bits(64)));  // ABI=64
typedef vint32m1_t  m1_32   __attribute__((riscv_rvv_vector_bits(32)));  // ABI=32
typedef vint32m2_t  m2_128  __attribute__((riscv_rvv_vector_bits(128))); // ABI=64
typedef vint32mf2_t mf2_64  __attribute__((riscv_rvv_vector_bits(64)));  // ABI=128

// CHECK-LABEL: define dso_local noundef <vscale x 2 x i32> @f_m1_128
m1_128 f_m1_128(m1_128 x) { return x; }

// CHECK-LABEL: define dso_local riscv_vls_cc(64) {{.*}}<vscale x 2 x i32> @f_m1_64
m1_64 f_m1_64(m1_64 x) { return x; }

// CHECK-LABEL: define dso_local riscv_vls_cc(32) {{.*}}<vscale x 2 x i32> @f_m1_32
m1_32 f_m1_32(m1_32 x) { return x; }

// CHECK-LABEL: define dso_local riscv_vls_cc(64) {{.*}}<vscale x 4 x i32> @f_m2_128
m2_128 f_m2_128(m2_128 x) { return x; }

// CHECK-LABEL: define dso_local noundef <vscale x 1 x i32> @f_mf2_64
mf2_64 f_mf2_64(mf2_64 x) { return x; }

// Same ABI_VLEN, and each parameter keeps its own LMUL.
// CHECK-LABEL: define dso_local noundef <vscale x 2 x i32> @f_mix_128
// CHECK-SAME:    (<vscale x 2 x i32> {{[^,]*}}, <vscale x 1 x i32> {{.*}})
m1_128 f_mix_128(m1_128 a, mf2_64 b) { (void)b; return a; }

// CHECK-LABEL: define dso_local {{.*}}i32 @plain
// CHECK-NOT:   riscv_vls_cc
int plain(int x) { return x + 1; }

// A struct follows the ABI_VLEN of its field.
struct S128 { m1_128 a; };
// CHECK-LABEL: define dso_local <vscale x 2 x i32> @g_struct_128
struct S128 g_struct_128(struct S128 x) { return x; }

struct S64 { m1_64 a; };
// CHECK-LABEL: define dso_local riscv_vls_cc(64) {{.*}}@g_struct_64
struct S64 g_struct_64(struct S64 x) { return x; }

typedef vbool32_t b32_4 __attribute__((riscv_rvv_vector_bits(4))); // ABI=128
typedef vbool32_t b32_2 __attribute__((riscv_rvv_vector_bits(2))); // ABI=64
typedef vbool64_t b64_1 __attribute__((riscv_rvv_vector_bits(1))); // ABI=64

// CHECK-LABEL: define dso_local noundef <vscale x 2 x i1> @f_b32_4
b32_4 f_b32_4(b32_4 x) { return x; }

// CHECK-LABEL: define dso_local riscv_vls_cc(64) {{.*}}<vscale x 2 x i1> @f_b32_2
b32_2 f_b32_2(b32_2 x) { return x; }

// CHECK-LABEL: define dso_local riscv_vls_cc(64) {{.*}}<vscale x 2 x i32> @f_mask_data
// CHECK-SAME:    (<vscale x 2 x i1> {{[^,]*}}, <vscale x 2 x i32> {{.*}})
m1_64 f_mask_data(b32_2 m, m1_64 a) { (void)m; return a; }

// CHECK-LABEL: define dso_local riscv_vls_cc(64) {{.*}}<vscale x 1 x i1> @f_b64_1
b64_1 f_b64_1(b64_1 x) { return x; }
