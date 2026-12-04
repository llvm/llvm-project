// RUN: %clang_cc1 -std=c++17 -triple amdgcn-amd-amdhsa -x hip \
// RUN:   -fcuda-is-device --hipstdpar -fcxx-exceptions -fexceptions \
// RUN:   -fclangir -emit-cir %s -o - | FileCheck %s --check-prefix=CIR
// RUN: %clang_cc1 -std=c++17 -triple amdgcn-amd-amdhsa -x hip \
// RUN:   -fcuda-is-device --hipstdpar -fcxx-exceptions -fexceptions \
// RUN:   -fclangir -emit-llvm %s -o - | FileCheck %s --check-prefix=LLVM
// RUN: %clang_cc1 -std=c++17 -triple amdgcn-amd-amdhsa -x hip \
// RUN:   -fcuda-is-device --hipstdpar -fcxx-exceptions -fexceptions \
// RUN:   -emit-llvm %s -o - | FileCheck %s --check-prefix=OGCG
// RUN: %clang_cc1 -std=c++17 -triple amdgcn-amd-amdhsa -x c++ \
// RUN:   -fcxx-exceptions -fexceptions -fclangir -emit-cir %s -o - \
// RUN:   | FileCheck %s --check-prefix=AMDGPU-RTTI
// RUN: %clang_cc1 -std=c++17 -triple amdgcn-amd-amdhsa -x c++ \
// RUN:   -fcxx-exceptions -fexceptions -fclangir -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefix=AMDGPU-RTTI-LLVM
// RUN: %clang_cc1 -std=c++17 -triple amdgcn-amd-amdhsa -x c++ \
// RUN:   -fcxx-exceptions -fexceptions -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefix=AMDGPU-RTTI-LLVM

struct X {
  ~X();
};

struct Guard {
  ~Guard();
};

inline void throw_int() {
  throw 1;
}

inline void throw_object() {
  throw X{};
}

inline void throw_with_cleanup() {
  Guard guard;
  throw 2;
}

inline void throw_object_with_cleanup() {
  Guard guard;
  throw X{};
}

int main() {
  throw_int();
  throw_object();
  throw_with_cleanup();
  throw_object_with_cleanup();
}

// HIP device code does not emit RTTI, so throws do not carry a type-info
// symbol. Lowering materializes a null pointer in the global address space.

// CIR: module
// CIR-NOT: cir.global {{.*}} @_ZTI

// CIR-LABEL: cir.func{{.*}} @_Z9throw_intv()
// CIR: %[[EXCEPTION:.*]] = cir.alloc.exception 4 -> !cir.ptr<!s32i>
// CIR: cir.throw %[[EXCEPTION]] : !cir.ptr<!s32i>

// CIR-LABEL: cir.func{{.*}} @_Z12throw_objectv()
// CIR: %[[EXCEPTION:.*]] = cir.alloc.exception 1 -> !cir.ptr<!rec_X>
// CIR: cir.throw %[[EXCEPTION]] : !cir.ptr<!rec_X> dtor @_ZN1XD1Ev

// A non-offload AMDGPU compilation still emits RTTI in the target's global
// address space.
// AMDGPU-RTTI: cir.global {{.*}} target_address_space(1) @_ZTIi : !cir.ptr<!u8i, target_address_space(1)>
// AMDGPU-RTTI: cir.throw %{{.*}} : !cir.ptr<!s32i> type_info @_ZTIi

// AMDGPU-RTTI-LLVM: @_ZTIi = external addrspace(1) constant ptr addrspace(1)
// AMDGPU-RTTI-LLVM: call void @__cxa_throw(ptr %{{.*}}, ptr addrspace(1) @_ZTIi, ptr null)
// AMDGPU-RTTI-LLVM: declare void @__cxa_throw(ptr, ptr addrspace(1), ptr)

// LLVM-LABEL: define{{.*}} void @_Z9throw_intv()
// LLVM: call void @__cxa_throw(ptr %{{.*}}, ptr addrspace(1) null, ptr null)
// LLVM-LABEL: define{{.*}} void @_Z12throw_objectv()
// LLVM: call void @__cxa_throw(ptr %{{.*}}, ptr addrspace(1) null, ptr @_ZN1XD1Ev)
// LLVM-LABEL: define{{.*}} void @_Z18throw_with_cleanupv()
// LLVM: invoke void @__cxa_throw(ptr %{{.*}}, ptr addrspace(1) null, ptr null)
// LLVM-LABEL: define{{.*}} void @_Z25throw_object_with_cleanupv()
// LLVM: invoke void @__cxa_throw(ptr %{{.*}}, ptr addrspace(1) null, ptr @_ZN1XD1Ev)
// LLVM: declare void @__cxa_throw(ptr, ptr addrspace(1), ptr)

// OGCG-LABEL: define{{.*}} void @_Z9throw_intv()
// OGCG: call void @__cxa_throw(ptr %{{.*}}, ptr addrspace(1) null, ptr null)
// OGCG-LABEL: define{{.*}} void @_Z12throw_objectv()
// OGCG: call void @__cxa_throw(ptr %{{.*}}, ptr addrspace(1) null, ptr @_ZN1XD1Ev)
// OGCG-LABEL: define{{.*}} void @_Z18throw_with_cleanupv()
// OGCG: call void @__cxa_throw(ptr %{{.*}}, ptr addrspace(1) null, ptr null)
// OGCG-LABEL: define{{.*}} void @_Z25throw_object_with_cleanupv()
// OGCG: call void @__cxa_throw(ptr %{{.*}}, ptr addrspace(1) null, ptr @_ZN1XD1Ev)
// OGCG: declare void @__cxa_throw(ptr, ptr addrspace(1), ptr)
