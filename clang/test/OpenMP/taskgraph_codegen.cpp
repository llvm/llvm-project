// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=60 -x c++ -triple x86_64-unknown-unknown -emit-llvm %s -o - | FileCheck %s
// RUN: %clang_cc1 -fopenmp -fopenmp-version=60 -x c++ -std=c++11 -triple x86_64-unknown-unknown -emit-pch -o %t %s
// RUN: %clang_cc1 -fopenmp -fopenmp-version=60 -x c++ -triple x86_64-unknown-unknown -std=c++11 -include-pch %t -verify %s -emit-llvm -o - | FileCheck %s
// RUN: %clang_cc1 -verify -fopenmp-simd -fopenmp-version=60 -x c++ -triple x86_64-unknown-unknown -emit-llvm %s -o - | FileCheck %s --check-prefix=SIMD
// expected-no-diagnostics

#ifndef HEADER
#define HEADER

// The body of a taskgraph construct is outlined and called in place.

// CHECK-LABEL: define {{.*}}i32 @main(
// CHECK:         [[AGG_CAPTURED:%.*]] = alloca %struct.anon, align 8
// CHECK:         [[X_REF:%.*]] = getelementptr inbounds {{.*}}ptr [[AGG_CAPTURED]],
// CHECK-NEXT:    store ptr %x, ptr [[X_REF]], align 8
// CHECK-NEXT:    call void @taskgraph.omp_outlined.(ptr [[AGG_CAPTURED]])
// CHECK:         ret i32

// CHECK-LABEL: define internal void @taskgraph.omp_outlined.(
// CHECK:         call i32 @__kmpc_omp_task(

// SIMD-LABEL: define {{.*}}i32 @main(
// SIMD-NOT:     taskgraph
// SIMD-NOT:     __kmpc
// SIMD:         ret i32
int main() {
  int x = 0;

#pragma omp taskgraph
  {
#pragma omp task shared(x)
    {
      x++;
    }
  }

  return x;
}

#endif
