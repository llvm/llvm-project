; The OpenCL environment forbids an Initializer on Workgroup variables, so a
; non-null one cannot be dropped.

; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown %s -o /dev/null 2>&1 | FileCheck %s

; CHECK: LLVM ERROR: Workgroup variable 'wg' cannot have a non-null initializer

@wg = internal addrspace(3) global i32 5, align 4

define spir_kernel void @k(ptr addrspace(1) %out) {
  %v = load i32, ptr addrspace(3) @wg
  store i32 %v, ptr addrspace(1) %out
  ret void
}
