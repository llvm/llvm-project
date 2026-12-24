// REQUIRES: nvptx-registered-target

// RUN: not %clang_cc1 -fclangir -std=c++11 -fcuda-is-device -triple nvptx64-nvidia-cuda -DDIRECT -emit-llvm -o /dev/null %s 2>&1 | FileCheck %s
// RUN: not %clang_cc1 -fclangir -std=c++11 -fcuda-is-device -triple nvptx64-nvidia-cuda -DTRUE_BRANCH -emit-llvm -o /dev/null %s 2>&1 | FileCheck %s
// RUN: not %clang_cc1 -fclangir -std=c++11 -fcuda-is-device -triple nvptx64-nvidia-cuda -DFALSE_BRANCH -emit-llvm -o /dev/null %s 2>&1 | FileCheck %s
// RUN: not %clang_cc1 -fclangir -std=c++11 -fcuda-is-device -triple nvptx64-nvidia-cuda -DNESTED -emit-llvm -o /dev/null %s 2>&1 | FileCheck %s

template <typename T, int dim>
struct __attribute__((device_builtin_surface_type)) surface {
  int desc[2];
};

using Surface = surface<void, 2>;

__attribute__((device)) Surface global_surface;

__attribute__((device))
void accept_surface(Surface s) {}

#if defined(DIRECT)
__attribute__((device))
void direct_global() {
  accept_surface(global_surface);
}
#elif defined(TRUE_BRANCH)
__attribute__((device))
void global_true(bool cond, Surface s) {
  accept_surface(cond ? global_surface : s);
}
#elif defined(FALSE_BRANCH)
__attribute__((device))
void global_false(bool cond, Surface s) {
  accept_surface(cond ? s : global_surface);
}
#elif defined(NESTED)
__attribute__((device))
void nested_global(bool c1, bool c2, Surface a, Surface b) {
  accept_surface(c1 ? a : (c2 ? b : global_surface));
}
#endif

// CHECK: error: ClangIR code gen Not Yet Implemented: CUDA device global surface copy
// CHECK-NOT: error:
