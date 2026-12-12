// RUN: %clang_cc1 -verify -fopenmp -debug-info-kind=standalone -triple powerpc64le-unknown-linux-gnu -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,PPC64
// RUN: %clang_cc1 -verify -fopenmp -debug-info-kind=standalone -triple x86_64-unknown-linux-gnu -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,X86_64
// expected-no-diagnostics

// A reference variable captured by copy is captured as the referenced type.

void sink(bool, int _Complex, _BitInt(33));

// CHECK-LABEL: define internal void @_Z4refsRbRCiRDB33_.omp_outlined_debug__(
// PPC64-SAME:    ptr noalias noundef %{{[^,]+}}, ptr noalias noundef %{{[^,]+}}, i1 noundef zeroext %{{[^,]+}}, i32 noundef %{{[^,]+}}, i32 noundef %{{[^,]+}}, i33 noundef signext %{{[^,)]+}})
// X86_64-SAME:   ptr noalias noundef %{{[^,]+}}, ptr noalias noundef %{{[^,]+}}, i1 noundef{{( zeroext)?}} %{{[^,]+}}, i64 noundef %{{[^,]+}}, i64 noundef %{{[^,)]+}})
//
// CHECK-LABEL: define internal void @_Z4refsRbRCiRDB33_.omp_outlined(
// CHECK-SAME:    ptr noalias noundef %{{[^,]+}}, ptr noalias noundef %{{[^,]+}}, i64 noundef %{{[^,]+}}, i64 noundef %{{[^,]+}}, i64 noundef %{{[^,)]+}})
// PPC64:         call void @_Z4refsRbRCiRDB33_.omp_outlined_debug__(ptr noundef %{{[^,]+}}, ptr noundef %{{[^,]+}}, i1 noundef zeroext %{{[^,]+}}, i32 noundef %{{[^,]+}}, i32 noundef %{{[^,]+}}, i33 noundef signext %{{[^,)]+}})
// X86_64:        call void @_Z4refsRbRCiRDB33_.omp_outlined_debug__(ptr noundef %{{[^,]+}}, ptr noundef %{{[^,]+}}, i1 noundef zeroext %{{[^,]+}}, i64 noundef %{{[^,]+}}, i64 noundef %{{[^,)]+}})
void refs(bool &b, int _Complex &c, _BitInt(33) &i) {
#pragma omp parallel firstprivate(b, c, i)
  sink(b, c, i);
}
