// RUN: %clang_cc1 -std=c++17 -triple avr -fcxx-exceptions -fexceptions -emit-llvm %s -o - | FileCheck %s -DAS=1
// RUN: %clang_cc1 -std=c++17 -triple spirv64-intel -fcxx-exceptions -fexceptions -emit-llvm %s -o - | FileCheck %s -DAS=9
// RUN: %clang_cc1 -std=c++17 -triple spirv32-intel -fcxx-exceptions -fexceptions -emit-llvm %s -o - | FileCheck %s --check-prefix=INTEL32

// The destructor parameter of __cxa_throw is a function pointer, so it uses
// the program address space even when that differs from the default one.

struct X {
  ~X();
};

struct Guard {
  ~Guard();
};

void throw_int() { throw 1; }

void throw_object() { throw X{}; }

void throw_with_cleanup() {
  Guard guard;
  throw 2;
}

void throw_object_with_cleanup() {
  Guard guard;
  throw X{};
}

// CHECK-LABEL: define{{.*}} @_Z9throw_intv()
// CHECK: call {{.*}}@__cxa_throw({{.*}}, ptr addrspace([[AS]]) null)
// CHECK-LABEL: define{{.*}} @_Z12throw_objectv()
// CHECK: call {{.*}}@__cxa_throw({{.*}}, ptr addrspace([[AS]]) @_ZN1XD1Ev)
// CHECK-LABEL: define{{.*}} @_Z18throw_with_cleanupv()
// CHECK: invoke {{.*}}@__cxa_throw({{.*}}, ptr addrspace([[AS]]) null)
// CHECK-LABEL: define{{.*}} @_Z25throw_object_with_cleanupv()
// CHECK: invoke {{.*}}@__cxa_throw({{.*}}, ptr addrspace([[AS]]) @_ZN1XD1Ev)

// INTEL32-LABEL: define{{.*}} @_Z9throw_intv()
// INTEL32: call {{.*}}@__cxa_throw({{.*}}, ptr null)
// INTEL32-LABEL: define{{.*}} @_Z12throw_objectv()
// INTEL32: call {{.*}}@__cxa_throw({{.*}}, ptr @_ZN1XD1Ev)
// INTEL32-LABEL: define{{.*}} @_Z18throw_with_cleanupv()
// INTEL32: invoke {{.*}}@__cxa_throw({{.*}}, ptr null)
// INTEL32-LABEL: define{{.*}} @_Z25throw_object_with_cleanupv()
// INTEL32: invoke {{.*}}@__cxa_throw({{.*}}, ptr @_ZN1XD1Ev)
