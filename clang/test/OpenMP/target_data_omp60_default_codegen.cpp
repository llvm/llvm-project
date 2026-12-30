// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=60 -std=c++20 -Wno-vla-cxx-extension -verify -emit-llvm %s -o - | FileCheck %s --check-prefixes=CHECK,NOTGT
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=60 -fopenmp-targets=x86_64-unknown-linux-gnu -std=c++20 -Wno-vla-cxx-extension -verify -emit-llvm %s -o - | FileCheck %s --check-prefixes=CHECK,TGT
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=60 -fopenmp-targets=x86_64-unknown-linux-gnu -std=c++20 -Wno-vla-cxx-extension -x c++ -emit-pch -o %t %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=60 -fopenmp-targets=x86_64-unknown-linux-gnu -std=c++20 -Wno-vla-cxx-extension -include-pch %t -verify -emit-llvm %s -o - | FileCheck %s --check-prefixes=CHECK,TGT

// expected-no-diagnostics

// From OpenMP 6.0, the block of a 'target data' runs in a task. Without
// 'nowait', that task is a merged task, which uses the data environment of the
// code around it. So with default(private) or default(firstprivate), the
// implicit clauses that Sema builds make no copy: the block uses the original
// variables, variable-length arrays included.

#ifndef HEADER
#define HEADER

struct S {
  int a, b;
};

// CHECK-LABEL: define {{.*}}void @_Z2dpPii(
// CHECK:       [[X:%x.addr]] = alloca i32
// CHECK-NOT:   alloca i32
// TGT:         call void @__tgt_target_data_begin_mapper(
// CHECK:       store i32 21, ptr [[X]]
// TGT:         call void @__tgt_target_data_end_mapper(
// NOTGT-NOT:   __tgt_target_data
// CHECK:       ret void
void dp(int *p, int x) {
#pragma omp target data map(tofrom : p[0:1]) default(private)
  x = 21;
}

// CHECK-LABEL: define {{.*}}void @_Z3dfpPii(
// CHECK:       [[X:%x.addr]] = alloca i32
// CHECK-NOT:   alloca i32
// TGT:         call void @__tgt_target_data_begin_mapper(
// CHECK:       store i32 22, ptr [[X]]
// TGT:         call void @__tgt_target_data_end_mapper(
// CHECK:       ret void
void dfp(int *p, int x) {
#pragma omp target data map(tofrom : p[0:1]) default(firstprivate)
  x = 22;
}

// A structured binding is stored through its decomposition, with no copy.
// CHECK-LABEL: define {{.*}}void @_Z4bindPi(
// CHECK:       [[DEC:%.+]] = alloca %struct.S
// CHECK-NOT:   alloca i32
// TGT:         call void @__tgt_target_data_begin_mapper(
// CHECK:       [[A:%a]] = getelementptr {{.*}}ptr [[DEC]]
// CHECK-NEXT:  store i32 23, ptr [[A]]
// TGT:         call void @__tgt_target_data_end_mapper(
// TGT:         call void @__tgt_target_data_begin_mapper(
// CHECK:       [[B:%b]] = getelementptr {{.*}}ptr [[DEC]]
// CHECK-NEXT:  store i32 24, ptr [[B]]
// TGT:         call void @__tgt_target_data_end_mapper(
// CHECK:       ret void
void bind(int *p) {
  auto [a, b] = S{1, 2};
#pragma omp target data map(tofrom : p[0:1]) default(private)
  a = 23;
#pragma omp target data map(tofrom : p[0:1]) default(firstprivate)
  b = 24;
}

// CHECK-LABEL: define {{.*}}void @_Z7tmpl_fpIiEvPT_S0_(
// CHECK:       [[X:%x.addr]] = alloca i32
// CHECK-NOT:   alloca i32
// CHECK:       store i32 25, ptr [[X]]
// CHECK:       ret void
template <typename T> void tmpl_fp(T *p, T x) {
#pragma omp target data map(tofrom : p[0:1]) default(firstprivate)
  x = 25;
}

void inst(int *p) { tmpl_fp(p, 1); }

// A variable-length array: the block stores into the original array.
// CHECK-LABEL: define {{.*}}void @_Z3vlaPii(
// CHECK:       [[VLA:%vla]] = alloca i32, i64
// CHECK-NOT:   alloca i32
// TGT:         call void @__tgt_target_data_begin_mapper(
// CHECK:       [[E:%.+]] = getelementptr {{.*}}ptr [[VLA]]
// CHECK-NEXT:  store i32 26, ptr [[E]]
// TGT:         call void @__tgt_target_data_end_mapper(
// CHECK:       ret void
void vla(int *p, int n) {
  int v[n];
#pragma omp target data map(tofrom : p[0:1]) default(private)
  v[0] = 26;
}

#endif // HEADER
