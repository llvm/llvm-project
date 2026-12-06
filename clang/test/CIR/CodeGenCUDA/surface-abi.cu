// REQUIRES: nvptx-registered-target

// RUN: %clang_cc1 -fclangir -std=c++11 -fcuda-is-device -triple nvptx64-nvidia-cuda -emit-cir -o - %s | FileCheck --check-prefix=CIR %s
// RUN: %clang_cc1 -fclangir -std=c++11 -fcuda-is-device -triple nvptx64-nvidia-cuda -emit-llvm -o - %s | FileCheck --check-prefix=LLVM %s
// RUN: %clang_cc1 -std=c++11 -fcuda-is-device -triple nvptx64-nvidia-cuda -emit-llvm -o - %s | FileCheck --check-prefix=LLVM %s

template <typename T, int dim>
struct __attribute__((device_builtin_surface_type)) surface {
  int desc[2];
};

using Surface = surface<void, 2>;

// CIR-LABEL: cir.func {{.*}} @_Z14accept_surface7surfaceIvLi2EE
// CIR-SAME: (%[[ARG:.*]]: !cir.cuda_surface
// CIR: %[[ADDR:.*]] = cir.alloca "s" align(4)
// CIR: cir.store align(4) %[[ARG]], %[[ADDR]]

// LLVM-LABEL: define {{.*}}void @_Z14accept_surface7surfaceIvLi2EE
// LLVM-SAME: (i64 %[[ARG:.*]])
// LLVM: %[[ADDR:.*]] = alloca i64, align 4
// LLVM: store i64 %[[ARG]], ptr %[[ADDR]], align 4

__attribute__((device))
void accept_surface(Surface s) {}

// CIR-LABEL: cir.func {{.*}} @_Z14return_surface7surfaceIvLi2EE
// CIR-SAME: -> !cir.cuda_surface
// CIR: cir.load align(4)
// CIR: cir.store align(4)
// CIR: cir.return %{{.*}} : !cir.cuda_surface

// LLVM-LABEL: define {{.*}}i64 @_Z14return_surface7surfaceIvLi2EE
// LLVM: %[[HANDLE:.*]] = load i64, ptr %{{.*}}, align 4
// LLVM: ret i64 %[[HANDLE]]

__attribute__((device))
Surface return_surface(Surface s) {
  return s;
}

// CIR-LABEL: cir.func {{.*}} @_Z12call_surface7surfaceIvLi2EE
// CIR: cir.call @_Z14accept_surface7surfaceIvLi2EE
// CIR-SAME: (!cir.cuda_surface) -> ()

// LLVM-LABEL: define {{.*}}void @_Z12call_surface7surfaceIvLi2EE
// LLVM: call void @_Z14accept_surface7surfaceIvLi2EE(i64

__attribute__((device))
void call_surface(Surface s) {
  accept_surface(s);
}

// CIR-LABEL: cir.func {{.*}} @_Z19call_return_surface7surfaceIvLi2EE
// CIR: cir.call @_Z14return_surface7surfaceIvLi2EE
// CIR-SAME: (!cir.cuda_surface) -> !cir.cuda_surface
// CIR: cir.return %{{.*}} : !cir.cuda_surface

// LLVM-LABEL: define {{.*}}i64 @_Z19call_return_surface7surfaceIvLi2EE
// LLVM: %[[RESULT:.*]] = call i64 @_Z14return_surface7surfaceIvLi2EE(i64
// LLVM-NEXT: ret i64 %[[RESULT]]

__attribute__((device))
Surface call_return_surface(Surface s) {
  return return_surface(s);
}
