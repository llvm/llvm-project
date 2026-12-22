// RUN: %clang_cc1 -verify -fopenmp-simd -x c++ -std=c++11 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o - | FileCheck %s --check-prefix=SIMD --implicit-check-not=__kmpc
// RUN: %clang_cc1 -verify -fopenmp-simd -fblocks -DBLOCKS -x c++ -std=c++11 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o - | FileCheck %s --check-prefix=BLOCKS-SIMD --implicit-check-not=__kmpc
// expected-no-diagnostics

// In simd-only mode a non-simd directive is emitted inline with its body.
// Here the directive is inside a lambda or a block, and its loop counter or
// a variable in a clause is a capture.

void bar(int);
int g;
int i;

#ifndef BLOCKS
// The loop counter of a worksharing loop is a lambda capture.
// SIMD-LABEL: define internal void @"_ZZ11for_counteriENK3$_0clEv"(
// SIMD:         store i32 0, ptr
// SIMD:         call void @_Z3bari(
void for_counter(int n) {
  int c;
  [&] {
#pragma omp for
    for (c = 0; c < n; ++c)
      bar(c);
  }();
}

// The same with a combined construct.
// SIMD-LABEL: define internal void @"_ZZ20parallel_for_counteriENK3$_0clEv"(
// SIMD:         store i32 0, ptr
// SIMD:         call void @_Z3bari(
void parallel_for_counter(int n) {
  int c;
  [&] {
#pragma omp parallel for
    for (c = 0; c < n; ++c)
      bar(c);
  }();
}

// A combined construct lists the same variables at each of its levels. Each
// lambda capture is read only once.
// SIMD-LABEL: define internal void @"_ZZ8combinediENK3$_0clEv"(
// SIMD:         [[THIS:%.*]] = load ptr, ptr {{%.*}}, align 8
// SIMD-NEXT:    getelementptr inbounds nuw i8, ptr [[THIS]], i64 0
// SIMD-NEXT:    load ptr, ptr
// SIMD-NEXT:    getelementptr inbounds nuw i8, ptr [[THIS]], i64 8
// SIMD-NEXT:    load ptr, ptr
// SIMD-NEXT:    store i32 0, ptr
void combined(int n) {
  int x = 0;
  [&] {
#pragma omp target teams distribute parallel for
    for (int i = 0; i < n; ++i)
      x += i;
  }();
}

void bar2(int, int);

// The second loop counter appears only in the ordered clause. Both counters
// are lambda captures; the loop uses its own copies of them.
// SIMD-LABEL: define internal void @"_ZZ15ordered_counteriENK3$_0clEv"(
// SIMD:         [[I:%.*]] = alloca i32, align 4
// SIMD-NEXT:    [[J:%.*]] = alloca i32, align 4
// SIMD:         store i32 0, ptr [[I]], align 4
// SIMD:         store i32 0, ptr [[J]], align 4
// SIMD:         call void @_Z4bar2ii(
void ordered_counter(int n) {
  int i, j;
  [&] {
#pragma omp for ordered(2)
    for (i = 0; i < n; ++i)
      for (j = 0; j < n; ++j) {
#pragma omp ordered depend(sink : i - 1, j)
        bar2(i, j);
#pragma omp ordered depend(source)
      }
  }();
}

// The loop counter is a global that an outer region makes private. The
// lambda captures the private copy, so the global is not written.
// SIMD-LABEL: define internal void @"_ZZ23private_global_taskloopiENK3$_0clEv"(
// SIMD-NOT:     store i32 {{.*}}, ptr @i,
// SIMD:         call void @_Z3bari(
// SIMD-NOT:     store i32 {{.*}}, ptr @i,
// SIMD:         ret void
void private_global_taskloop(int n) {
#pragma omp parallel private(i)
  [&] {
#pragma omp taskloop
    for (i = 0; i < n; ++i)
      bar(i);
  }();
}

// firstprivate of a global that an outer region makes private. The task
// writes the private copy, not the global.
// SIMD-LABEL: define internal void @"_ZZ27private_global_firstprivatevENK3$_0clEv"(
// SIMD-NOT:     store i32 1, ptr @g,
// SIMD:         store i32 1, ptr
// SIMD-NOT:     store i32 1, ptr @g,
// SIMD:         ret void
void private_global_firstprivate() {
#pragma omp parallel private(g)
  [&] {
#pragma omp task firstprivate(g)
    g = 1;
  }();
}

int main() {
  for_counter(4);
  combined(4);
  parallel_for_counter(4);
  ordered_counter(4);
  private_global_taskloop(4);
  private_global_firstprivate();
  return 0;
}
#else
// The loop counter of a worksharing loop is a block capture.
// BLOCKS-SIMD-LABEL: define internal void @___Z17for_counter_blocki_block_invoke(
// BLOCKS-SIMD:         call void @_Z3bari(
void for_counter_block(int n) {
  __block int c;
  ^{
#pragma omp for
    for (c = 0; c < n; ++c)
      bar(c);
  }();
}

// A task in a block uses a global that an outer region makes private. The
// block code must not use values of the enclosing function.
// BLOCKS-SIMD-LABEL: define internal void @___Z25private_global_task_blockv_block_invoke(
// BLOCKS-SIMD:         call void @_Z3bari(
void private_global_task_block() {
#pragma omp parallel private(i)
  ^{
#pragma omp task
    bar(i);
  }();
}

int main() {
  for_counter_block(4);
  private_global_task_block();
  return 0;
}
#endif
