// RUN: %clang_cc1 -triple powerpc-unknown-linux-gnu -target-feature +altivec \
// RUN:   -emit-llvm -o - %s | FileCheck %s --check-prefixes=ALTIVEC,VR
// RUN: %clang_cc1 -triple powerpc-unknown-linux-gnu -emit-llvm -o - %s \
// RUN:   | FileCheck %s --check-prefixes=NOALTIVEC
// RUN: %clang_cc1 -triple powerpc-unknown-linux-gnu -target-feature +altivec \
// RUN:   -target-feature +vsx -emit-llvm -o - %s | FileCheck %s --check-prefixes=VSX,VR

// A _Complex value that does not fit in the GPRs left goes on the stack, and
// padding fills those GPRs. The count of GPRs left has to match what the
// backend uses: an AltiVec vector goes in a vector register, not in GPRs.

typedef int v4i32 __attribute__((vector_size(16)));
typedef long long v2i64 __attribute__((vector_size(16)));

// VR-LABEL: define{{.*}} void @two_vectors(<4 x i32> noundef %a, <4 x i32> noundef %b, [4 x i32] noundef %z.coerce)
// NOALTIVEC-LABEL: define{{.*}} void @two_vectors(<4 x i32> noundef %a, <4 x i32> noundef %b, [4 x i32] noundef %z.coerce)
void two_vectors(v4i32 a, v4i32 b, _Complex double z) {}

// VR-LABEL: define{{.*}} void @vector_int(<4 x i32> noundef %a, i32 noundef %i0, [4 x i32] noundef %z.coerce)
// NOALTIVEC-LABEL: define{{.*}} void @vector_int(<4 x i32> noundef %a, i32 noundef %i0, [3 x i32] %0, [4 x i32] noundef %z.coerce)
void vector_int(v4i32 a, int i0, _Complex double z) {}

// VR-LABEL: define{{.*}} void @vectors_then_ints(<4 x i32> noundef %a, <4 x i32> noundef %b, <4 x i32> noundef %c, i32 noundef %i0, i32 noundef %i1, i32 noundef %i2, i32 noundef %i3, i32 noundef %i4, i32 noundef %i5, [2 x i32] %0, [4 x i32] noundef %z.coerce)
// NOALTIVEC-LABEL: define{{.*}} void @vectors_then_ints(<4 x i32> noundef %a, <4 x i32> noundef %b, <4 x i32> noundef %c, i32 noundef %i0, i32 noundef %i1, i32 noundef %i2, i32 noundef %i3, i32 noundef %i4, i32 noundef %i5, [4 x i32] noundef %z.coerce)
void vectors_then_ints(v4i32 a, v4i32 b, v4i32 c, int i0, int i1, int i2,
                       int i3, int i4, int i5, _Complex double z) {}

// Without VSX, the backend splits a vector of i64 into GPR pairs, even with
// AltiVec.
// ALTIVEC-LABEL: define{{.*}} void @i64_vector(<2 x i64> noundef %a, i32 noundef %i0, [3 x i32] %0, [4 x i32] noundef %z.coerce)
// NOALTIVEC-LABEL: define{{.*}} void @i64_vector(<2 x i64> noundef %a, i32 noundef %i0, [3 x i32] %0, [4 x i32] noundef %z.coerce)
// VSX-LABEL: define{{.*}} void @i64_vector(<2 x i64> noundef %a, i32 noundef %i0, [4 x i32] noundef %z.coerce)
void i64_vector(v2i64 a, int i0, _Complex double z) {}
