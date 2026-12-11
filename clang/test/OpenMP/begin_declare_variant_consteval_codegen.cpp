// RUN: %clang_cc1 -triple x86_64-unknown-unknown -fopenmp -std=c++20 -verify -emit-llvm -o - %s | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-unknown-unknown -fopenmp-simd -std=c++20 -verify -emit-llvm -o - %s | FileCheck %s
// expected-no-diagnostics

// Consteval calls into an `omp begin declare variant` region are dispatched to
// the variant and folded; the implicit base is never referenced.

#pragma omp begin declare variant match(implementation = {vendor(llvm)})
consteval int f() { return 1; }
consteval int id(int x) { return x; }

struct D {
  int v;
  constexpr ~D() {}
};
consteval int get(const D &d) { return d.v; }

int with_default(int x = f()) { return x; }

int inside() { return f(); }
int nested() { return id(id(f())); }
int cleanups() { return get(D{3}); }

struct T {
  int v;
  ~T();
};
T mk() { return {1}; }
#pragma omp end declare variant

#pragma omp begin declare variant match(implementation = {vendor(llvm), extension(allow_templates)})
template <class T> consteval T tf(T x) { return x; }
#pragma omp end declare variant

int outside() { return f(); }
int tmpl() { return tf(5); }
int call_default() { return with_default(); }
int class_dtor() { return mk().v; }

constexpr int c = f();
static_assert(c == 1, "");

// CHECK-LABEL: define {{.*}} @{{"_Z[0-9]+inside\$ompvariant\$.*"}}()
// CHECK-NOT:     call
// CHECK:         ret i32 1

// CHECK-LABEL: define {{.*}} @{{"_Z[0-9]+nested\$ompvariant\$.*"}}()
// CHECK-NOT:     call
// CHECK:         ret i32 1

// CHECK-LABEL: define {{.*}} @{{"_Z[0-9]+cleanups\$ompvariant\$.*"}}()
// CHECK-NOT:     call
// CHECK:         ret i32 3

// CHECK-LABEL: define {{.*}} @_Z7outsidev()
// CHECK-NOT:     call
// CHECK:         ret i32 1

// CHECK-LABEL: define {{.*}} @_Z4tmplv()
// CHECK-NOT:     call
// CHECK:         ret i32 5

// CHECK-LABEL: define {{.*}} @_Z12call_defaultv()
// CHECK:         call {{.*}} @{{"_Z[0-9]+with_default\$ompvariant\$.*"}}(i32 noundef 1)

// CHECK-LABEL: define {{.*}} @_Z10class_dtorv()
// CHECK:         call void @{{"_Z[0-9]+mk\$ompvariant\$.*"}}(ptr {{.*}}sret
// CHECK:         call void @_ZN1TD1Ev(
// CHECK-NOT:     call void @_ZN1TD1Ev(
// CHECK:         ret i32

// CHECK-NOT: @_Z1fv
// CHECK-NOT: @_Z2mkv
