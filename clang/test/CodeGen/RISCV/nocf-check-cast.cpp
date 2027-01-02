// RUN: %clang_cc1 -triple=riscv64-unknown-linux-gnu -std=c++11 -O1 \
// RUN:   -fcf-protection=branch -mcf-branch-label-scheme=unlabeled \
// RUN:   -emit-llvm -o - %s | FileCheck %s

// calls through types annotated with nocf_check must become software guarded
// under cf-protection=branch even if the original type is not annotated.

using TypedFn = void (*)(int *);
using CheckedFn = void (*)(void *);
typedef void (*UncheckedFn)(void *) __attribute__((nocf_check));

// CHECK-LABEL: define{{.*}} @checked_cast(
// CHECK: call void %{{[^ (]+}}({{.*}}) #[[CHECKED_ATTR:[0-9]+]]
//
extern "C" void checked_cast(TypedFn callee, void *argument) {
  reinterpret_cast<CheckedFn>(callee)(argument);
}

// CHECK-LABEL: define{{.*}} @unchecked_cast(
// CHECK: call void %{{[^ (]+}}({{.*}}) #[[UNCHECKED_ATTR:[0-9]+]]
//
extern "C" void unchecked_cast(TypedFn callee, void *argument) {
  reinterpret_cast<UncheckedFn>(callee)(argument);
}

// CHECK: attributes #[[CHECKED_ATTR]] = {
// CHECK-NOT: nocf_check
// CHECK-SAME: }
// CHECK: attributes #[[UNCHECKED_ATTR]] = { {{.*}}nocf_check{{.*}} }