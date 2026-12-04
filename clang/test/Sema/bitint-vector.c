// RUN: %clang_cc1 -fsyntax-only -triple x86_64-unknown-linux-gnu -fenable-matrix -verify %s

typedef unsigned _BitInt(1) u1;
typedef _BitInt(2) i2;
typedef unsigned _BitInt(2) u2;
typedef _BitInt(3) i3;
typedef unsigned _BitInt(3) u3;
typedef unsigned _BitInt(4) u4;
typedef _BitInt(5) i5;
typedef unsigned _BitInt(12) u12;
typedef _BitInt(24) i24;

typedef u1 v8u1 __attribute__((ext_vector_type(8)));
typedef u1 v8u1_vec __attribute__((vector_size(1)));
typedef u2 v4u2 __attribute__((ext_vector_type(4)));
typedef u3 v10u3 __attribute__((ext_vector_type(10)));
typedef i3 v10i3 __attribute__((ext_vector_type(10)));
typedef u4 v8u4 __attribute__((ext_vector_type(8)));
typedef i5 v8i5 __attribute__((vector_size(5)));
typedef u12 v4u12 __attribute__((vector_size(6)));
typedef i24 v3i24 __attribute__((ext_vector_type(3)));

_Static_assert(sizeof(v8u1) == 1, "");
_Static_assert(_Alignof(v8u1) == 1, "");
_Static_assert(sizeof(v4u2) == 1, "");
_Static_assert(_Alignof(v4u2) == 1, "");
_Static_assert(sizeof(v10u3) == 4, "");
_Static_assert(_Alignof(v10u3) == 4, "");
_Static_assert(sizeof(v10i3) == 4, "");
_Static_assert(_Alignof(v10i3) == 4, "");
_Static_assert(sizeof(v8u4) == 4, "");
_Static_assert(_Alignof(v8u4) == 4, "");
_Static_assert(sizeof(v8i5) == 8, ""); // 40 bits -> align ceil pow2 = 8 bytes
_Static_assert(sizeof(v4u12) == 8, ""); // 48 bits -> align ceil pow2 = 8 bytes
_Static_assert(sizeof(v3i24) == 16, ""); // 72 bits -> align ceil pow2 = 16 bytes

typedef i3 v10i3_cmp __attribute__((ext_vector_type(10)));
typedef u3 v10u3_cmp __attribute__((ext_vector_type(10)));

void test_ops(v10u3 a, v10u3 b, v10i3 sa, v10i3 sb, v8u1 b1, v8u1 b2,
              v8u1_vec bv1, v8u1_vec bv2) {
  v10u3 sum = a + b;
  v10i3_cmp c1 = a == b;
  v10i3_cmp c2 = sa < sb;
  _Bool sc __attribute__((ext_vector_type(8))) = b1 == b2;
  signed char svc __attribute__((vector_size(8))) = bv1 == bv2;
  (void)sum;
  (void)c1;
  (void)c2;
  (void)sc;
  (void)svc;

  a.x = 1;
  u3 e = a.x;
  (void)e;
  // expected-error@+1{{address of vector element requested}}
  (void)&a[0];
  // expected-error@+1{{address of vector element requested}}
  (void)&a.x;
}

// Non-multiple vector_size still rejected:
// expected-error@+1{{vector size not an integral multiple of component size}}
typedef u3 bad_vsize __attribute__((vector_size(4)));

// Storage padded integer width must fit in LLVM IntegerType::MAX_INT_BITS:
// expected-error@+1{{vector size too large}}
typedef u3 huge_ext_vec __attribute__((ext_vector_type(3000000)));
// expected-error@+1{{vector size too large}}
typedef u3 huge_vec_size __attribute__((vector_size(1200000)));

// Matrices still require power-of-2 _BitInt element widths:
// expected-error@+1{{'_BitInt' matrix element width must be a power of 2}}
typedef i3 bad_mat __attribute__((matrix_type(2, 2)));
