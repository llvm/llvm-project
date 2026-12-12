// RUN: %clang_cc1 -std=c++2c -fopenmp -triple x86_64-unknown-linux-gnu -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,OMP
// RUN: %clang_cc1 -std=c++2c -fopenmp-simd -triple x86_64-unknown-linux-gnu -emit-llvm -o - %s | FileCheck %s --check-prefixes=CHECK,SIMD

int g(int);

void parallel_in_expansion(int n) {
  template for (auto x : {1, 2}) {
#pragma omp parallel
    g(x + n);
  }
}

void simd_in_expansion() {
  template for (auto x : {1, 2}) {
#pragma omp simd
    for (int i = 0; i < x; i++)
      g(i);
  }
}

template <typename... Ts>
void dependent_expansion(Ts... ts) {
  template for (auto x : {ts...}) {
#pragma omp parallel for
    for (int i = 0; i < 2; i++)
      g(x + i);
  }
}
template void dependent_expansion<int, int>(int, int);

// CHECK-LABEL: define {{.*}}void @_Z21parallel_in_expansioni(
// OMP: call void (ptr, i32, ptr, ...) @__kmpc_fork_call(ptr @{{.+}}, i32 2, ptr @[[OUTLINED1:_Z21parallel_in_expansioni.omp_outlined]], ptr %{{.+}}, ptr %{{.+}})
// OMP: call void (ptr, i32, ptr, ...) @__kmpc_fork_call(ptr @{{.+}}, i32 2, ptr @[[OUTLINED2:_Z21parallel_in_expansioni.omp_outlined.[0-9]+]], ptr %{{.+}}, ptr %{{.+}})
// SIMD-NOT: @__kmpc_fork_call
// SIMD: call {{.*}}i32 @_Z1gi(
// SIMD-NOT: @__kmpc_fork_call
// SIMD: call {{.*}}i32 @_Z1gi(
// SIMD-NOT: @__kmpc_fork_call

// OMP: define internal void @[[OUTLINED1]](
// OMP: call {{.*}}i32 @_Z1gi(
// OMP: define internal void @[[OUTLINED2]](
// OMP: call {{.*}}i32 @_Z1gi(

// CHECK-LABEL: define {{.*}}void @_Z17simd_in_expansionv(
// CHECK: br label %{{.+}}, !llvm.loop ![[LOOP1:[0-9]+]]
// CHECK: br label %{{.+}}, !llvm.loop ![[LOOP2:[0-9]+]]

// CHECK-LABEL: define {{.*}}void @_Z19dependent_expansionIJiiEEvDpT_(
// OMP: call void (ptr, i32, ptr, ...) @__kmpc_fork_call(ptr @{{.+}}, i32 1, ptr @[[OUTLINED3:_Z19dependent_expansionIJiiEEvDpT_.omp_outlined]], ptr %{{.+}})
// OMP: call void (ptr, i32, ptr, ...) @__kmpc_fork_call(ptr @{{.+}}, i32 1, ptr @[[OUTLINED4:_Z19dependent_expansionIJiiEEvDpT_.omp_outlined.[0-9]+]], ptr %{{.+}})
// SIMD-NOT: @__kmpc_fork_call
// SIMD: call {{.*}}i32 @_Z1gi(
// SIMD-NOT: @__kmpc_fork_call
// SIMD: call {{.*}}i32 @_Z1gi(
// SIMD-NOT: @__kmpc_fork_call

// OMP: define internal void @[[OUTLINED3]](
// OMP: call void @__kmpc_for_static_init_4(
// OMP: define internal void @[[OUTLINED4]](
// OMP: call void @__kmpc_for_static_init_4(

// CHECK: ![[LOOP1]] = distinct !{![[LOOP1]], !{{[0-9]+}}, ![[VEC:[0-9]+]]}
// CHECK: ![[VEC]] = !{!"llvm.loop.vectorize.enable"}
// CHECK: ![[LOOP2]] = distinct !{![[LOOP2]], !{{[0-9]+}}, ![[VEC]]}
