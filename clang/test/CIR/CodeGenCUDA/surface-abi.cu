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
// CIR-SAME: (%[[ARG:[^:]+]]: !cir.cuda_surface
// CIR-SAME: -> !cir.cuda_surface
// CIR: %[[RET:.*]] = cir.alloca "" align(4) return_slot
// CIR: %[[ADDR:.*]] = cir.alloca "s" align(4)
// CIR: cir.store align(4) %[[ARG]], %[[ADDR]]
// CIR: %[[HANDLE:.*]] = cir.load align(4) %[[ADDR]]
// CIR: cir.store align(4) %[[HANDLE]], %[[RET]]
// CIR: %[[RESULT:.*]] = cir.load align(4) %[[RET]]
// CIR: cir.return %[[RESULT]] : !cir.cuda_surface

// LLVM-LABEL: define {{.*}}i64 @_Z14return_surface7surfaceIvLi2EE
// LLVM-SAME: (i64 %[[ARG:[^ )]+]])
// LLVM: %[[ADDR:.*]] = alloca i64, align 4
// LLVM: store i64 %[[ARG]], ptr %[[ADDR]], align 4
// LLVM: %[[HANDLE:.*]] = load i64, ptr %[[ADDR]], align 4
// LLVM: ret i64 %[[HANDLE]]

__attribute__((device))
Surface return_surface(Surface s) {
  return s;
}

// CIR-LABEL: cir.func {{.*}} @_Z12call_surface7surfaceIvLi2EE
// CIR-SAME: (%[[ARG:[^:]+]]: !cir.cuda_surface
// CIR: %[[ADDR:.*]] = cir.alloca "s" align(4)
// CIR: %[[TMP:.*]] = cir.alloca "agg.tmp0" align(4)
// CIR: cir.store align(4) %[[ARG]], %[[ADDR]]
// CIR: %[[HANDLE:.*]] = cir.load align(4) %[[ADDR]]
// CIR: cir.store align(4) %[[HANDLE]], %[[TMP]]
// CIR: %[[COPY:.*]] = cir.load align(4) %[[TMP]]
// CIR: cir.call @_Z14accept_surface7surfaceIvLi2EE(%[[COPY]])
// CIR-SAME: (!cir.cuda_surface) -> ()

// LLVM-LABEL: define {{.*}}void @_Z12call_surface7surfaceIvLi2EE
// LLVM-SAME: (i64 %[[ARG:[^ )]+]])
// LLVM: %[[ADDR:.*]] = alloca i64, align 4
// LLVM: %[[TMP:.*]] = alloca i64, align 4
// LLVM: store i64 %[[ARG]], ptr %[[ADDR]], align 4
// LLVM: %[[HANDLE:.*]] = load i64, ptr %[[ADDR]], align 4
// LLVM: store i64 %[[HANDLE]], ptr %[[TMP]], align 4
// LLVM: %[[COPY:.*]] = load i64, ptr %[[TMP]], align 4
// LLVM: call void @_Z14accept_surface7surfaceIvLi2EE(i64 %[[COPY]])

__attribute__((device))
void call_surface(Surface s) {
  accept_surface(s);
}

// CIR-LABEL: cir.func {{.*}} @_Z19call_return_surface7surfaceIvLi2EE
// CIR-SAME: (%[[ARG:[^:]+]]: !cir.cuda_surface
// CIR-SAME: -> !cir.cuda_surface
// CIR: %[[RET:.*]] = cir.alloca "" align(4) return_slot
// CIR: %[[ADDR:.*]] = cir.alloca "s" align(4)
// CIR: %[[TMP:.*]] = cir.alloca "agg.tmp0" align(4)
// CIR: cir.store align(4) %[[ARG]], %[[ADDR]]
// CIR: %[[HANDLE:.*]] = cir.load align(4) %[[ADDR]]
// CIR: cir.store align(4) %[[HANDLE]], %[[TMP]]
// CIR: %[[COPY:.*]] = cir.load align(4) %[[TMP]]
// CIR: %[[CALL:.*]] = cir.call @_Z14return_surface7surfaceIvLi2EE(%[[COPY]])
// CIR-SAME: (!cir.cuda_surface) -> !cir.cuda_surface
// CIR: cir.store align(4) %[[CALL]], %[[RET]]
// CIR: %[[RESULT:.*]] = cir.load align(4) %[[RET]]
// CIR: cir.return %[[RESULT]] : !cir.cuda_surface

// LLVM-LABEL: define {{.*}}i64 @_Z19call_return_surface7surfaceIvLi2EE
// LLVM-SAME: (i64 %[[ARG:[^ )]+]])
// LLVM: %[[ADDR:.*]] = alloca i64, align 4
// LLVM: %[[TMP:.*]] = alloca i64, align 4
// LLVM: store i64 %[[ARG]], ptr %[[ADDR]], align 4
// LLVM: %[[HANDLE:.*]] = load i64, ptr %[[ADDR]], align 4
// LLVM: store i64 %[[HANDLE]], ptr %[[TMP]], align 4
// LLVM: %[[COPY:.*]] = load i64, ptr %[[TMP]], align 4
// LLVM: %[[RESULT:.*]] = call i64 @_Z14return_surface7surfaceIvLi2EE(i64 %[[COPY]])
// LLVM-NEXT: ret i64 %[[RESULT]]

__attribute__((device))
Surface call_return_surface(Surface s) {
  return return_surface(s);
}

// CIR-LABEL: cir.func {{.*}} @_Z19conditional_surface
// CIR: %[[SELECTED:.*]] = cir.ternary
// CIR: cir.yield
// CIR: cir.yield
// CIR: %[[HANDLE:.*]] = cir.load align(4) %[[SELECTED]]
// CIR: cir.store align(4) %[[HANDLE]], %[[TMP:.*]] :
// CIR: %[[COPY:.*]] = cir.load align(4) %[[TMP]]
// CIR: cir.call @_Z14accept_surface7surfaceIvLi2EE(%[[COPY]])

// LLVM-LABEL: define {{.*}}void @_Z19conditional_surface
// LLVM: %[[SELECTED:.*]] = phi ptr
// LLVM: %[[HANDLE:.*]] = load i64, ptr %[[SELECTED]], align 4
// LLVM: store i64 %[[HANDLE]], ptr %[[TMP:.*]], align 4
// LLVM: %[[COPY:.*]] = load i64, ptr %[[TMP]], align 4
// LLVM: call void @_Z14accept_surface7surfaceIvLi2EE(i64 %[[COPY]])

__attribute__((device))
void conditional_surface(bool cond, Surface a, Surface b) {
  accept_surface(cond ? a : b);
}

// CIR-LABEL: cir.func {{.*}} @_Z14nested_surface
// CIR: %[[OUTER:.*]] = cir.ternary
// CIR: %[[INNER:.*]] = cir.ternary
// CIR: cir.yield %[[INNER]]
// CIR: %[[HANDLE:.*]] = cir.load align(4) %[[OUTER]]
// CIR: cir.store align(4) %[[HANDLE]], %[[TMP:.*]] :
// CIR: %[[COPY:.*]] = cir.load align(4) %[[TMP]]
// CIR: cir.call @_Z14accept_surface7surfaceIvLi2EE(%[[COPY]])

// LLVM-LABEL: define {{.*}}void @_Z14nested_surface
// LLVM: phi ptr
// LLVM: %[[SELECTED:.*]] = phi ptr
// LLVM: %[[HANDLE:.*]] = load i64, ptr %[[SELECTED]], align 4
// LLVM: store i64 %[[HANDLE]], ptr %[[TMP:.*]], align 4
// LLVM: %[[COPY:.*]] = load i64, ptr %[[TMP]], align 4
// LLVM: call void @_Z14accept_surface7surfaceIvLi2EE(i64 %[[COPY]])

__attribute__((device))
void nested_surface(bool c1, bool c2, Surface a, Surface b) {
  accept_surface(c1 ? (c2 ? a : b) : a);
}
