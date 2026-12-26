// RUN: %clang_cc1 -verify -fopenmp-simd -x c++ -std=c++11 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o - | FileCheck %s --implicit-check-not=__kmpc
// RUN: %clang_cc1 -verify -fopenmp-simd -fblocks -DBLOCKS -x c++ -std=c++11 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o - | FileCheck %s --check-prefixes=CHECK,BLOCKS --implicit-check-not=__kmpc
// expected-no-diagnostics

// In simd-only mode, a loop inside a target region whose loop counter is a
// global variable (https://github.com/llvm/llvm-project/issues/63943). The
// loop updates the global itself.

int a;
void bar(int);

// CHECK-LABEL: define {{.*}}void @_Z16teams_distributev(
// CHECK:         store i32 0, ptr @a, align 4
// CHECK:         [[A:%.*]] = load i32, ptr @a, align 4
// CHECK-NEXT:    icmp slt i32 [[A]], 10
// CHECK:         store i32 {{%.*}}, ptr @a, align 4
void teams_distribute() {
#pragma omp target teams distribute
  for (a = 0; a < 10; a++)
    ;
}

// CHECK-LABEL: define {{.*}}void @_Z12parallel_forv(
// CHECK:         store i32 0, ptr @a, align 4
// CHECK:         icmp slt i32 {{%.*}}, 10
// CHECK:         [[A:%.*]] = load i32, ptr @a, align 4
// CHECK-NEXT:    call void @_Z3bari(i32 noundef [[A]])
// CHECK:         store i32 {{%.*}}, ptr @a, align 4
void parallel_for() {
#pragma omp target parallel for
  for (a = 0; a < 10; a++)
    bar(a);
}

// CHECK-LABEL: define {{.*}}void @_Z6nestedv(
// CHECK:         store i32 0, ptr @a, align 4
// CHECK:         store i32 {{%.*}}, ptr @a, align 4
void nested() {
#pragma omp target
#pragma omp parallel for
  for (a = 0; a < 10; a++)
    bar(a);
}

// CHECK-LABEL: define internal void @"_ZZ9in_lambdavENK3$_0clEv"(
// CHECK:         store i32 0, ptr @a, align 4
// CHECK:         store i32 {{%.*}}, ptr @a, align 4
void in_lambda() {
  [&] {
#pragma omp target teams distribute
    for (a = 0; a < 10; a++)
      ;
  }();
}

#ifdef BLOCKS
// BLOCKS-LABEL: define internal void @___Z8in_blockv_block_invoke(
// BLOCKS:         store i32 0, ptr @a, align 4
// BLOCKS:         store i32 {{%.*}}, ptr @a, align 4
void in_block() {
  ^{
#pragma omp target teams distribute
    for (a = 0; a < 10; a++)
      ;
  }();
}
#endif

int main() {
  teams_distribute();
  parallel_for();
  nested();
  in_lambda();
#ifdef BLOCKS
  in_block();
#endif
  return 0;
}
