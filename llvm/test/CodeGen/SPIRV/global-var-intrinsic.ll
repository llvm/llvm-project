; Ensure that the backend satisfies the requirement of the verifier
; that disallows uses of intrinsic global variables.

; int *ptr_0 = nullptr;
; void *ptr_1 = ptr_0;
; clang -S -emit-llvm --target=spir example.cpp

; Test passes if use of "-verify-machineinstrs" doesn't lead to crash.
; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_INTEL_function_pointers -spirv-emit-init-fini-kernel=false %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_INTEL_function_pointers -spirv-emit-init-fini-kernel=false %s -o - -filetype=obj | spirv-val %}
; CHECK: OpName %[[#]] "key"
; CHECK: OpFunction

; RUN: not llc -verify-machineinstrs -O0 -mtriple=spirv64-unknown-unknown -spirv-emit-init-fini-kernel=false %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECK-ERROR
; CHECK-ERROR: Function used as a data pointer requires SPV_INTEL_function_pointers extension

@ptr_0 = dso_local global ptr null, align 4
@ptr_1 = dso_local global ptr null, align 4
@llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 65535, ptr @_GLOBAL__sub_I_example.cpp, ptr null }]
@key = addrspace(1) global i32 poison
@llvm.global_dtors = appending global [1 x { i32, ptr, ptr addrspace(1) }] [{ i32, ptr, ptr addrspace(1) } { i32 65535, ptr @_GLOBAL__sub_I_example.cpp, ptr addrspace(1) @key }]

define internal spir_func void @__cxx_global_var_init() {
entry:
  %0 = load ptr, ptr @ptr_0, align 4
  store ptr %0, ptr @ptr_1, align 4
  ret void
}

define internal spir_func void @_GLOBAL__sub_I_example.cpp() {
entry:
  call spir_func void @__cxx_global_var_init()
  ret void
}
