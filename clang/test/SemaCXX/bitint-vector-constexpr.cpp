// RUN: %clang_cc1 -fsyntax-only -std=c++20 -triple x86_64-unknown-linux-gnu -verify %s
// RUN: %clang_cc1 -fsyntax-only -std=c++20 -triple x86_64-unknown-linux-gnu -fexperimental-new-constant-interpreter -verify %s
// RUN: %clang_cc1 -fsyntax-only -std=c++20 -triple s390x-unknown-linux-gnu -verify %s
// RUN: %clang_cc1 -fsyntax-only -std=c++20 -triple s390x-unknown-linux-gnu -fexperimental-new-constant-interpreter -verify %s

using u1 = unsigned _BitInt(1);
using u2 = unsigned _BitInt(2);
using u3 = unsigned _BitInt(3);
using i3 = _BitInt(3);
using i4 = _BitInt(4);
using u4 = unsigned _BitInt(4);
using u12 = unsigned _BitInt(12);

using v8u1 = u1 __attribute__((ext_vector_type(8)));
using v4u2 = u2 __attribute__((ext_vector_type(4)));
using v4i3 = i3 __attribute__((ext_vector_type(4)));
using v4i4 = i4 __attribute__((ext_vector_type(4)));
using v4u4 = u4 __attribute__((ext_vector_type(4)));
using v8u4 = u4 __attribute__((ext_vector_type(8)));
using v8u3 = u3 __attribute__((ext_vector_type(8)));
using v10u3 = u3 __attribute__((ext_vector_type(10)));
using v10i3 = i3 __attribute__((ext_vector_type(10)));
using v2u12 = u12 __attribute__((ext_vector_type(2)));

constexpr v10u3 v_add = v10u3{1, 2, 3, 4, 5, 6, 7, 0, 1, 2} +
                        v10u3{2, 3, 4, 5, 6, 7, 0, 1, 2, 3};
static_assert(v_add[0] == 3 && v_add[1] == 5 && v_add[2] == 7 && v_add[3] == 1);

constexpr v10i3 v_sadd = v10i3{-2, -1, 1, 2, 0, 0, 0, 0, 0, 0} +
                         v10i3{-1, 2, 1, 1, 0, 0, 0, 0, 0, 0};
static_assert(v_sadd[0] == -3 && v_sadd[1] == 1 && v_sadd[2] == 2 && v_sadd[3] == 3);

constexpr auto v_shuf = __builtin_shufflevector(v_add, v_add, 0, 2, 3);
static_assert(v_shuf[0] == 3 && v_shuf[1] == 7 && v_shuf[2] == 1);

constexpr u3 test_constexpr_fn(v10u3 a, unsigned i) {
  a[i] += 2;
  return a[i];
}
static_assert(test_constexpr_fn(v_add, 3) == 3);

constexpr auto v_cmp = (v10u3{1, 2, 3} == v10u3{1, 5, 3});
static_assert(v_cmp[0] == -1 && v_cmp[1] == 0 && v_cmp[2] == -1);

// __builtin_bit_cast for exact byte-multiple packed _BitInt vectors:
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
constexpr v4u2 bc_u2{1, 2, 3, 0};
static_assert(__builtin_bit_cast(unsigned char, bc_u2) == 0x39);
constexpr v4u2 bc_u2_rt = __builtin_bit_cast(v4u2, static_cast<unsigned char>(0xE4));
static_assert(bc_u2_rt[0] == 0 && bc_u2_rt[1] == 1 && bc_u2_rt[2] == 2 && bc_u2_rt[3] == 3);

constexpr v4u4 bc_u4{0x1, 0x2, 0xA, 0xF};
static_assert(__builtin_bit_cast(unsigned short, bc_u4) == 0xFA21);
constexpr v4u4 bc_u4_rt = __builtin_bit_cast(v4u4, static_cast<unsigned short>(0x1234));
static_assert(bc_u4_rt[0] == 4 && bc_u4_rt[1] == 3 && bc_u4_rt[2] == 2 && bc_u4_rt[3] == 1);

constexpr v4i4 bc_i4{-1, -8, 7, -2};
static_assert(__builtin_bit_cast(unsigned short, bc_i4) == 0xE78F);
constexpr v4i4 bc_i4_rt = __builtin_bit_cast(v4i4, static_cast<unsigned short>(0xE78F));
static_assert(bc_i4_rt[0] == -1 && bc_i4_rt[1] == -8 && bc_i4_rt[2] == 7 && bc_i4_rt[3] == -2);

constexpr v8u4 bc_u4x8{0x0, 0x1, 0x2, 0x3, 0x4, 0x5, 0x6, 0x7};
static_assert(__builtin_bit_cast(unsigned int, bc_u4x8) == 0x76543210U);

constexpr v8u1 bc_u1{1, 0, 1, 1, 0, 0, 1, 0};
static_assert(__builtin_bit_cast(unsigned char, bc_u1) == 0x4D);
#else
constexpr v4u4 bc_u4{0x1, 0x2, 0xA, 0xF};
static_assert(__builtin_bit_cast(unsigned short, bc_u4) == 0x12AF);
constexpr v4u4 bc_u4_rt = __builtin_bit_cast(v4u4, static_cast<unsigned short>(0x12AF));
static_assert(bc_u4_rt[0] == 1 && bc_u4_rt[1] == 2 && bc_u4_rt[2] == 0xA && bc_u4_rt[3] == 0xF);

constexpr v4i4 bc_i4{-1, -8, 7, -2};
static_assert(__builtin_bit_cast(unsigned short, bc_i4) == 0xF87E);
constexpr v4i4 bc_i4_rt = __builtin_bit_cast(v4i4, static_cast<unsigned short>(0xF87E));
static_assert(bc_i4_rt[0] == -1 && bc_i4_rt[1] == -8 && bc_i4_rt[2] == 7 && bc_i4_rt[3] == -2);
#endif

// expected-error@+2{{constexpr variable 'bad_bc' must be initialized by a constant expression}}
// expected-note@+1{{element size 3 * element count 10 is not a multiple of the byte size 8}}
constexpr unsigned int bad_bc = __builtin_bit_cast(unsigned int, v10u3{1});

// expected-error@+2{{constexpr variable 'bad_bc_pad_u3' must be initialized by a constant expression}}
// expected-note@+1{{vector has 24 bits of element data in 32-bit storage}}
constexpr unsigned int bad_bc_pad_u3 = __builtin_bit_cast(unsigned int, v8u3{1});
// expected-error@+2{{constexpr variable 'bad_bc_pad_u12' must be initialized by a constant expression}}
// expected-note@+1{{vector has 24 bits of element data in 32-bit storage}}
constexpr unsigned int bad_bc_pad_u12 = __builtin_bit_cast(unsigned int, v2u12{1, 2});

void test_ref(v10u3 v) {
  // expected-error@+1{{non-const reference cannot bind to vector element}}
  u3 &r = v[0];
  (void)r;
}

v4u4 test_cond_mismatch(v4i3 c, v4u4 a, v4u4 b) {
  // expected-error@+1{{vector condition type 'v4i3' (vector of 4 'i3' values) and result type 'v4u4' (vector of 4 'u4' values) do not have elements of the same size}}
  return c ? a : b;
}

#if __BITINT_MAXWIDTH__ > 4194303
using uhalf = unsigned _BitInt(4194303);
using v8b = bool __attribute__((ext_vector_type(8)));
void test_cond_overflow(v8b m, uhalf a, uhalf b) {
  // expected-error@+1{{vector size too large}}
  (void)(m ? a : b);
}
#endif
