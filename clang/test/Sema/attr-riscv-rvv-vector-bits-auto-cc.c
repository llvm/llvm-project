// RUN: %clang_cc1 -triple riscv64-none-linux-gnu \
// RUN:   -target-feature +f -target-feature +d -target-feature +zve64d \
// RUN:   -ffreestanding -fsyntax-only -verify -mvscale-min=2 -mvscale-max=2 \
// RUN:   %s

// All riscv_rvv_vector_bits types in one signature must imply the same
// ABI_VLEN (N / LMUL, or lanes * R for a mask).

typedef __rvv_int32m1_t  vint32m1_t;
typedef __rvv_int32m2_t  vint32m2_t;
typedef __rvv_int32mf2_t vint32mf2_t;

typedef vint32m1_t  m1_128  __attribute__((riscv_rvv_vector_bits(128))); // ABI=128
typedef vint32m1_t  m1_64   __attribute__((riscv_rvv_vector_bits(64)));  // ABI=64
typedef vint32m1_t  m1_32   __attribute__((riscv_rvv_vector_bits(32)));  // ABI=32
typedef vint32m2_t  m2_128  __attribute__((riscv_rvv_vector_bits(128))); // ABI=64
typedef vint32m2_t  m2_256  __attribute__((riscv_rvv_vector_bits(256))); // ABI=128
typedef vint32mf2_t mf2_64  __attribute__((riscv_rvv_vector_bits(64)));  // ABI=128
typedef vint32mf2_t mf2_32  __attribute__((riscv_rvv_vector_bits(32)));  // ABI=64

m1_128 ok_all_128(m1_128 a, m1_128 b);
m1_64  ok_all_64(m1_64 a, m1_64 b);

m1_128 ok_mix_same_abi_128(m2_256 a, mf2_64 b);

m1_64 ok_mix_same_abi_64(m2_128 a, mf2_32 b);

m1_128 ok_with_int(m1_128 a, int b);

m1_128 bad_ret_vs_arg(m1_64 a); // expected-error {{inconsistent ABI VLEN values (saw both 128 and 64)}}
m1_64  bad_arg_vs_ret(m1_128 a); // expected-error {{inconsistent ABI VLEN values (saw both 64 and 128)}}
void   bad_two_args(m1_128 a, m1_64 b); // expected-error {{inconsistent ABI VLEN values (saw both 128 and 64)}}

// Same N, different LMUL.
void bad_lmul_128(m1_128 a, m2_128 b); // expected-error {{inconsistent ABI VLEN values (saw both 128 and 64)}}

void bad_32_64(m1_32 a, m1_64 b); // expected-error {{inconsistent ABI VLEN values (saw both 32 and 64)}}

struct S128 { m1_128 a; };
struct S64  { m1_64  a; };
struct Smix { m1_128 a; m1_64 b; };
struct SmixLmul { m1_128 a; m2_128 b; };

struct S128 ok_struct_128(struct S128 x);
struct S64  ok_struct_64(struct S64 x);

struct S128 bad_struct_vs_arg(m1_64 x); // expected-error {{inconsistent ABI VLEN values (saw both 128 and 64)}}

// A struct of mixed fields is not passed in vector registers.
void ok_struct_mixed(struct Smix x);
void ok_struct_mixed_lmul(struct SmixLmul x);
m1_64 ok_struct_mixed_vs_arg(struct Smix x, m1_64 y);

typedef __rvv_int32m4_t vint32m4_t;
typedef vint32m4_t m4_64 __attribute__((riscv_rvv_vector_bits(64))); // ABI=16

void bad_abi_16(m4_64 a); // expected-error {{'m4_64' (vector of 2 'int' values) implies an ABI VLEN of 16, which 'riscv_vls_cc' does not support; the ABI VLEN must be at least 32}}

// Only the first error is reported.
m4_64 bad_abi_16_twice(m4_64 a, m1_64 b); // expected-error {{'m4_64' (vector of 2 'int' values) implies an ABI VLEN of 16, which 'riscv_vls_cc' does not support; the ABI VLEN must be at least 32}}

__attribute__((riscv_vls_cc(64))) void ok_explicit_64(m1_64 a);

// A full-size typedef works with any explicit riscv_vls_cc.
__attribute__((riscv_vls_cc(256))) void ok_explicit_full(m1_128 a);

__attribute__((riscv_vls_cc(128))) void bad_explicit(m1_64 a); // expected-error {{'riscv_vls_cc(128)' does not match the ABI VLEN 64 implied by the RVV fixed-length vector types in this function signature}}

typedef __rvv_bool32_t vbool32_t;
typedef vbool32_t b32_4 __attribute__((riscv_rvv_vector_bits(4))); // ABI=128
typedef vbool32_t b32_2 __attribute__((riscv_rvv_vector_bits(2))); // ABI=64

m1_64 ok_mask_data_64(b32_2 m, m1_64 a);
m1_128 ok_mask_data_128(b32_4 m, m1_128 a);

m1_64 bad_mask_data(b32_4 m, m1_64 a); // expected-error {{inconsistent ABI VLEN values (saw both 64 and 128)}}
