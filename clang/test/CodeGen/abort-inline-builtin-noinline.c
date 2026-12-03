// RUN: %clang_cc1 -triple x86_64 -DATTR='__attribute__((naked))' -DBODY='__asm__("ret");' -emit-llvm -o - %s | FileCheck %s
// RUN: %clang_cc1 -triple msp430 -DATTR='__attribute__((interrupt(1)))' -DBODY= -emit-llvm -o - %s | FileCheck %s
//
// The `.inline` clone of an inline builtin is created as `alwaysinline`. It
// must drop that when the definition requires `noinline`, or the IR verifier
// rejects the module.

extern inline __attribute__((always_inline)) __attribute__((gnu_inline)) ATTR
void abort(void) {
  BODY
}

void call_abort(void) {
  abort();
}

// CHECK-DAG: call {{.*}}void @abort.inline()
// CHECK-DAG: define internal {{.*}}void @abort.inline() #[[ATTR:[0-9]+]]
// CHECK: attributes #[[ATTR]] = {{.*}} noinline
