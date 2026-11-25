// An instantiated template picks the implied riscv_vls_cc and its ABI tag.

// RUN: %clang_cc1 -triple riscv64-none-linux-gnu %s -emit-llvm -o - \
// RUN:   -target-feature +f -target-feature +d -target-feature +zve64d \
// RUN:   -mvscale-min=2 -mvscale-max=2 | FileCheck %s --check-prefixes=CHECK,FIXED
// RUN: %clang_cc1 -triple riscv64-none-linux-gnu %s -emit-llvm -o - \
// RUN:   -target-feature +f -target-feature +d -target-feature +zve64d \
// RUN:   -target-feature +zvl128b | FileCheck %s --check-prefixes=CHECK,ZVL

// REQUIRES: riscv-registered-target

#include <riscv_vector.h>

typedef vint32m1_t m1_64  __attribute__((riscv_rvv_vector_bits(64)));  // ABI=64
typedef vint32m1_t m1_128 __attribute__((riscv_rvv_vector_bits(128))); // ABI=128

template <typename T> T id(T x) { return x; }

struct A {
  template <typename T> T id(T x) { return x; }
};

void use_64(m1_64 a) {
  id(a);
  A().id(a);
}

// At a fixed VLEN of 128 the standard calling convention is kept.
void use_128(m1_128 a) {
  id(a);
  A().id(a);
}

// CHECK: define {{.*}}riscv_vls_cc(64) {{.*}}@_Z6use_64B15riscv_vls_cc_649__RVV_VLSIu15__rvv_int32m1_tLj64EE(
// CHECK: define linkonce_odr riscv_vls_cc(64) {{.*}}@_Z2idB15riscv_vls_cc_64I9__RVV_VLSIu15__rvv_int32m1_tLj64EEET_S1_(
// CHECK: define linkonce_odr riscv_vls_cc(64) {{.*}}@_ZN1A2idB15riscv_vls_cc_64I9__RVV_VLSIu15__rvv_int32m1_tLj64EEEET_S2_(
// FIXED: define {{.*}}void @_Z7use_1289__RVV_VLSIu15__rvv_int32m1_tLj128EE(
// FIXED: define linkonce_odr {{.*}}<vscale x 2 x i32> @_Z2idI9__RVV_VLSIu15__rvv_int32m1_tLj128EEET_S1_(
// FIXED: define linkonce_odr {{.*}}<vscale x 2 x i32> @_ZN1A2idI9__RVV_VLSIu15__rvv_int32m1_tLj128EEEET_S2_(
// ZVL:   define {{.*}}riscv_vls_cc(128) void @_Z7use_128B16riscv_vls_cc_1289__RVV_VLSIu15__rvv_int32m1_tLj128EE(
// ZVL:   define linkonce_odr riscv_vls_cc(128) {{.*}}@_Z2idB16riscv_vls_cc_128I9__RVV_VLSIu15__rvv_int32m1_tLj128EEET_S1_(
// ZVL:   define linkonce_odr riscv_vls_cc(128) {{.*}}@_ZN1A2idB16riscv_vls_cc_128I9__RVV_VLSIu15__rvv_int32m1_tLj128EEEET_S2_(
