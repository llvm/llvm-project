// RUN: %clang_cc1 -debug-info-kind=limited -emit-llvm -o - %s | FileCheck %s

// CHECK: define {{.*}}void @t1() [[ATTR:#[0-9]+]]
// CHECK: attributes [[ATTR]] = { noinline

void t1(void) __attribute__((noinline));

void t1(void)
{
}

