// The parameters of a coroutine are given to a constructor of its promise
// type if one is viable. An aggregate has none that takes them, although C++20
// lets a parenthesized list initialize an aggregate.
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++20 -emit-llvm %s -o - -disable-llvm-passes | FileCheck %s

#include "Inputs/coroutine.h"

struct task {
  struct promise_type {
    int result = 7;
    task get_return_object() { return {}; }
    std::suspend_always initial_suspend() { return {}; }
    std::suspend_always final_suspend() noexcept { return {}; }
    void return_void() {}
    void unhandled_exception() {}
  };
};

// CHECK-LABEL: define{{.*}} void @_Z1fi(
// CHECK: %__promise = alloca %"struct.task::promise_type"
// CHECK: call void @_ZN4task12promise_typeC1Ev(ptr {{.*}}%__promise)
task f(int n) { co_return; }
