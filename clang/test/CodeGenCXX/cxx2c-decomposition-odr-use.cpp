// RUN: %clang_cc1 -std=c++26 -triple x86_64-unknown-linux-gnu -emit-llvm -o - %s | FileCheck %s

struct S { int a; };
constexpr S s{1};
constexpr auto [x] = s;

// CHECK-DAG: @_ZDC1xE = internal constant %struct.S { i32 1 }
// CHECK-DAG: @_ZDC1yE = internal constant [1 x i32] [i32 1]

// CHECK-LABEL: define {{.*}} @_Z1fv(
// CHECK: %[[X_VALUE:.*]] = load i32, ptr @_ZDC1xE
// CHECK: ret i32 %[[X_VALUE]]
int f() { return x; }

constexpr int arr[] = {1};
constexpr auto [y] = arr;

// CHECK-LABEL: define {{.*}} @_Z1gv(
// CHECK: %[[Y_VALUE:.*]] = load i32, ptr @_ZDC1yE
// CHECK: ret i32 %[[Y_VALUE]]
int g() { return y; }
