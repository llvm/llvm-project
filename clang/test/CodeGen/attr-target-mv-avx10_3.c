// RUN: %clang_cc1 -triple x86_64-linux-gnu -emit-llvm %s -o - | FileCheck %s

// Check that avx10.3 is supported by function multiversioning and is
// prioritized over avx10.2 and apxf.

int __attribute__((target("default"))) foo(void) { return 0; }
int __attribute__((target("avx10.2"))) foo(void) { return 1; }
int __attribute__((target("apxf"))) foo(void) { return 2; }
int __attribute__((target("avx10.3"))) foo(void) { return 3; }

int bar(void) { return foo(); }

// CHECK-LABEL: define weak_odr ptr @foo.resolver()
// CHECK: call void @__cpu_indicator_init()
// CHECK: [[LOAD:%[^ ]+]] = load i32, ptr getelementptr inbounds nuw (i8, ptr @__cpu_features2, i64 8)
// CHECK: = and i32 [[LOAD]], -2147483648
// CHECK: ret ptr @foo.avx10.3
// CHECK: ret ptr @foo.apxf
// CHECK: ret ptr @foo.avx10.2
// CHECK: ret ptr @foo
