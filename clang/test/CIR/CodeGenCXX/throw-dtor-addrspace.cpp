// RUN: %clang_cc1 -std=c++17 -triple spirv64-amd-amdhsa -fcxx-exceptions -fexceptions -fclangir -emit-llvm %s -o %t-amd-cir.ll
// RUN: FileCheck --input-file=%t-amd-cir.ll %s -DAS=4 --check-prefixes=CHECK,SPIR
// RUN: %clang_cc1 -std=c++17 -triple spirv64-amd-amdhsa -fcxx-exceptions -fexceptions -emit-llvm %s -o %t-amd.ll
// RUN: FileCheck --input-file=%t-amd.ll %s -DAS=4 --check-prefixes=CHECK,CLASSIC
// RUN: %clang_cc1 -std=c++17 -triple spirv64-intel -fcxx-exceptions -fexceptions -fclangir -emit-llvm %s -o %t-intel-cir.ll
// RUN: FileCheck --input-file=%t-intel-cir.ll %s -DAS=9 --check-prefixes=CHECK,SPIR
// RUN: %clang_cc1 -std=c++17 -triple avr -fcxx-exceptions -fexceptions -fclangir -emit-llvm %s -o %t-avr-cir.ll
// RUN: FileCheck --input-file=%t-avr-cir.ll %s -DAS=1 --check-prefixes=CHECK,AVR

// The destructor pointer passed to __cxa_throw uses the program address space.
// Classic codegen uses the default address space, which matches only on AMD.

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

// CHECK-LABEL: define{{.*}} void @_Z9throw_intv()
// SPIR: call {{.*}}void @__cxa_throw(ptr{{.*}} %{{.*}}, ptr addrspace(1) addrspacecast (ptr @_ZTIi to ptr addrspace(1)), ptr addrspace([[AS]]) null)
// CLASSIC: call {{.*}}void @__cxa_throw(ptr{{.*}} %{{.*}}, ptr addrspace(1) @_ZTIi, ptr addrspace([[AS]]) null)
// AVR: call {{.*}}void @__cxa_throw(ptr{{.*}} %{{.*}}, ptr @_ZTIi, ptr addrspace([[AS]]) null)
// CHECK-LABEL: define{{.*}} void @_Z12throw_objectv()
// SPIR: call {{.*}}void @__cxa_throw(ptr{{.*}} %{{.*}}, ptr addrspace(1) addrspacecast (ptr @_ZTI1X to ptr addrspace(1)), ptr addrspace([[AS]]) @_ZN1XD1Ev)
// CLASSIC: call {{.*}}void @__cxa_throw(ptr{{.*}} %{{.*}}, ptr addrspace(1) @_ZTI1X, ptr addrspace([[AS]]) @_ZN1XD1Ev)
// AVR: call {{.*}}void @__cxa_throw(ptr{{.*}} %{{.*}}, ptr @_ZTI1X, ptr addrspace([[AS]]) @_ZN1XD1Ev)
// CHECK-LABEL: define{{.*}} void @_Z18throw_with_cleanupv()
// SPIR: invoke {{.*}}void @__cxa_throw(ptr{{.*}} %{{.*}}, ptr addrspace(1) addrspacecast (ptr @_ZTIi to ptr addrspace(1)), ptr addrspace([[AS]]) null)
// CLASSIC: invoke {{.*}}void @__cxa_throw(ptr{{.*}} %{{.*}}, ptr addrspace(1) @_ZTIi, ptr addrspace([[AS]]) null)
// AVR: invoke {{.*}}void @__cxa_throw(ptr{{.*}} %{{.*}}, ptr @_ZTIi, ptr addrspace([[AS]]) null)
// CHECK-LABEL: define{{.*}} void @_Z25throw_object_with_cleanupv()
// SPIR: invoke {{.*}}void @__cxa_throw(ptr{{.*}} %{{.*}}, ptr addrspace(1) addrspacecast (ptr @_ZTI1X to ptr addrspace(1)), ptr addrspace([[AS]]) @_ZN1XD1Ev)
// CLASSIC: invoke {{.*}}void @__cxa_throw(ptr{{.*}} %{{.*}}, ptr addrspace(1) @_ZTI1X, ptr addrspace([[AS]]) @_ZN1XD1Ev)
// AVR: invoke {{.*}}void @__cxa_throw(ptr{{.*}} %{{.*}}, ptr @_ZTI1X, ptr addrspace([[AS]]) @_ZN1XD1Ev)
