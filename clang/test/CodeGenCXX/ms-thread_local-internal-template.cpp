// RUN: %clang_cc1 %s -std=c++17 -triple=i686-pc-windows-msvc -fms-compatibility-version=19.25 -emit-llvm -o - | FileCheck %s --implicit-check-not=comdat
// RUN: %clang_cc1 %s -std=c++17 -triple=x86_64-pc-windows-msvc -fms-compatibility-version=19.25 -emit-llvm -o - | FileCheck %s --implicit-check-not=comdat

int f();

namespace {
template <int = 0> thread_local int n = f();

template <class T> struct S { static thread_local int m; };
template <class T> thread_local int S<T>::m = f();

template <int = 0> struct X { static inline thread_local int k = f(); };
} // namespace

int g() { return n<> + S<int>::m + X<>::k; }

// CHECK-DAG: @"??$n@$0A@@?A0x{{[0-9A-F]+}}@@3HA" = internal thread_local global i32 0, align 4
// CHECK-DAG: @"?m@?$S@H@?A0x{{[0-9A-F]+}}@@2HA" = internal thread_local global i32 0, align 4
// CHECK-DAG: @"?k@?$X@$0A@@?A0x{{[0-9A-F]+}}@@2HA" = internal thread_local global i32 0, align 4
// CHECK-DAG: @"__tls_init$initializer$" = internal constant ptr @__tls_init, section ".CRT$XDU"
// CHECK-NOT: $initializer$" = internal constant ptr @"??__E

// CHECK: define internal void @"??__E?$n@$0A@@?A0x{{[0-9A-F]+}}@@YAXXZ"()
// CHECK-NOT: br
// CHECK: call noundef i32 @"?f@@YAHXZ"()
// CHECK: ret void

// CHECK: define internal void @"??__E?m@?$S@H@?A0x{{[0-9A-F]+}}@@2HA@@YAXXZ"()
// CHECK-NOT: br
// CHECK: call noundef i32 @"?f@@YAHXZ"()
// CHECK: ret void

// CHECK: define internal void @"??__E?k@?$X@$0A@@?A0x{{[0-9A-F]+}}@@2HA@@YAXXZ"()
// CHECK-NOT: br
// CHECK: call noundef i32 @"?f@@YAHXZ"()
// CHECK: ret void

// CHECK: define internal void @__tls_init()
// CHECK-DAG: call void @"??__E?$n@$0A@@?A0x{{[0-9A-F]+}}@@YAXXZ"()
// CHECK-DAG: call void @"??__E?m@?$S@H@?A0x{{[0-9A-F]+}}@@2HA@@YAXXZ"()
// CHECK-DAG: call void @"??__E?k@?$X@$0A@@?A0x{{[0-9A-F]+}}@@2HA@@YAXXZ"()
