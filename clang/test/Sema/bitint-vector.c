// RUN: %clang_cc1 -fsyntax-only -triple x86_64-unknown-linux-gnu -fenable-matrix -verify %s
// RUN: %clang_cc1 -fsyntax-only -triple x86_64-unknown-linux-gnu -x cl -verify=opencl %s
// RUN: %clang_cc1 -fsyntax-only -triple spirv-unknown-vulkan1.3-compute -verify=spirv %s

#ifdef __OPENCL_C_VERSION__
typedef unsigned _BitInt(1) u1;
typedef unsigned _BitInt(3) u3;
typedef u1 v8u1 __attribute__((ext_vector_type(8)));
typedef u3 v4u3 __attribute__((ext_vector_type(4)));
typedef unsigned char v4u8 __attribute__((ext_vector_type(4)));

void test_opencl_u1_cmp(v8u1 a, v8u1 b) {
  signed char __attribute__((ext_vector_type(8))) c = (a == b);
  (void)c;
}

v4u8 test_opencl_cond_vec(v4u3 cond, v4u8 a, v4u8 b) {
  // opencl-error@+1{{vector condition type 'v4u3' (vector of 4 'u3' values) and result type 'v4u8' (vector of 4 'unsigned char' values) do not have elements of the same size}}
  return cond ? a : b;
}

v4u8 test_opencl_cond_scalar(v4u3 cond, unsigned char a, unsigned char b) {
  // opencl-error@+1{{vector condition type 'v4u3' (vector of 4 'u3' values) and result type (vector of 4 'unsigned char' values) do not have elements of the same size}}
  return cond ? a : b;
}
#elif defined(__SPIRV__)
typedef unsigned _BitInt(12) u12;
typedef u12 v2u12 __attribute__((ext_vector_type(2)));
_Static_assert(sizeof(v2u12) % _Alignof(v2u12) == 0, "");
struct SpirvArr { v2u12 a[2]; };
// spirv-no-diagnostics
#else
typedef unsigned _BitInt(1) u1;
typedef unsigned _BitInt(2) u2;
typedef _BitInt(3) i3;
typedef unsigned _BitInt(3) u3;
typedef unsigned _BitInt(4) u4;
typedef _BitInt(5) i5;
typedef unsigned _BitInt(12) u12;
typedef _BitInt(24) i24;
typedef unsigned _BitInt(24) u24;

typedef u1 v8u1 __attribute__((ext_vector_type(8)));
typedef u1 v8u1_vec __attribute__((vector_size(1)));
typedef u2 v4u2 __attribute__((ext_vector_type(4)));
typedef u3 v10u3 __attribute__((ext_vector_type(10)));
typedef i3 v10i3 __attribute__((ext_vector_type(10)));
typedef u4 v8u4 __attribute__((ext_vector_type(8)));
typedef u3 v8u3_gnu __attribute__((vector_size(3)));
typedef u4 v4u4_gnu __attribute__((vector_size(2)));
typedef u4 v8u4_gnu __attribute__((vector_size(4)));
typedef u4 v16u4_gnu __attribute__((vector_size(8)));
typedef i5 v8i5 __attribute__((vector_size(5)));
typedef u12 v4u12 __attribute__((vector_size(6)));
typedef i24 v3i24 __attribute__((ext_vector_type(3)));
typedef short v1i16_gnu __attribute__((vector_size(2)));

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
_Static_assert(sizeof(v8i5) == 8, "");
_Static_assert(sizeof(v4u12) == 8, "");
_Static_assert(sizeof(v3i24) == 16, "");

typedef i3 v10i3_cmp __attribute__((ext_vector_type(10)));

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

// Reject vectors exceeding IntegerType::MAX_INT_BITS.
// expected-error@+1{{vector size too large}}
typedef u3 huge_ext_vec __attribute__((ext_vector_type(3000000)));
// expected-error@+1{{vector size too large}}
typedef u3 huge_vec_size __attribute__((vector_size(1200000)));

typedef unsigned _BitInt(4194303) uhalf;
typedef uhalf v2uhalf __attribute__((ext_vector_type(2)));
void test_overflow_synth(v2uhalf v) {
  // expected-error@+1{{vector size too large}}
  (void)v.xxyy;
  // expected-error@+1{{vector size too large}}
  (void)__builtin_shufflevector(v, v, 0, 1, 0);
}

// Matrices still require power-of-2 _BitInt element widths:
// expected-error@+1{{'_BitInt' matrix element width must be a power of 2}}
typedef i3 bad_mat __attribute__((matrix_type(2, 2)));

void test_gnu_vector_casts(v8u3_gnu a3, v8u4_gnu a4, v16u4_gnu a16,
                           v4u4_gnu b4, v1i16_gnu s16, v8i5 a5, u24 x24,
                           unsigned _BitInt(3) __attribute__((vector_size(3))) raw_v8u3) {
  (void)(u24)a3;
  (void)(v8u3_gnu)x24;
  (void)(unsigned long long)a16;
  (void)(v16u4_gnu)0ULL;
  (void)(v1i16_gnu)b4;
  (void)(v4u4_gnu)s16;

  // Mismatched packed bit-widths are rejected:
  // expected-error@+1{{invalid conversion between vector type 'v8u4_gnu' (vector of 8 'u4' values) and 'v8u3_gnu' (vector of 8 'u3' values) of different size}}
  (void)(v8u4_gnu)a3;
  // expected-error@+1{{invalid conversion between vector type 'v8i5' (vector of 8 'i5' values) and integer type 'unsigned long long' of different size}}
  (void)(unsigned long long)a5;
  // expected-error@+1{{invalid conversion between vector type 'v8u4_gnu' (vector of 8 'u4' values) and integer type 'u24' (aka 'unsigned _BitInt(24)') of different size}}
  (void)(v8u4_gnu)x24;
  // expected-error@+1{{with an expression of incompatible type '__attribute__((__vector_size__(3))) unsigned _BitInt(3)'}}
  int *p = raw_v8u3;
  (void)p;
}
#endif
