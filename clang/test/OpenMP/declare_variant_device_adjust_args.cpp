// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp \
// RUN:   -fopenmp-version=60 -fopenmp-targets=nvptx64 -verify -ast-dump %s \
// RUN:   | FileCheck %s --check-prefix=HOST
// RUN: %clang_cc1 -triple nvptx64 -fopenmp -fopenmp-version=60 \
// RUN:   -fopenmp-targets=nvptx64 -fopenmp-is-target-device -verify -ast-dump \
// RUN:   %s | FileCheck %s --check-prefix=DEVICE

// OpenMP 6.0, 9.6: on a non-host device, a variant with adjust_args using
// need_device_ptr or need_device_addr is not a replacement candidate.

// expected-no-diagnostics

#pragma omp begin declare target
void ptr_variant(int *p);
#pragma omp declare variant(ptr_variant) match(construct = {dispatch}) \
    adjust_args(need_device_ptr : p)
void ptr_base(int *p);

void addr_variant(int &x);
#pragma omp declare variant(addr_variant) match(construct = {dispatch}) \
    adjust_args(need_device_addr : x)
void addr_base(int &x);

void nothing_variant(int *p);
#pragma omp declare variant(nothing_variant) match(construct = {dispatch}) \
    adjust_args(nothing : p)
void nothing_base(int *p);
#pragma omp end declare target

// HOST-LABEL: FunctionDecl {{.*}} test
// HOST: DeclRefExpr {{.*}} 'ptr_variant'
// HOST: DeclRefExpr {{.*}} 'addr_variant'
// HOST: DeclRefExpr {{.*}} 'nothing_variant'
// DEVICE-LABEL: FunctionDecl {{.*}} test
// DEVICE-NOT: 'ptr_variant'
// DEVICE-NOT: 'addr_variant'
// DEVICE: DeclRefExpr {{.*}} 'nothing_variant'
void test(int *p, int &x) {
#pragma omp target
  {
#pragma omp dispatch
    ptr_base(p);
#pragma omp dispatch
    addr_base(x);
#pragma omp dispatch
    nothing_base(p);
  }
}
