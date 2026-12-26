; RUN: opt -S -passes=spirv-emit-intrinsics %s -mtriple=spirv64-unknown-unknown -o - | FileCheck %s

; The cmpxchg pointer operand points to the compared value, not the { T, i1 } result.
; llc never sees a pointer cmpxchg here because AtomicExpand casts it to an integer.

; CHECK: call void @llvm.spv.assign.ptr.type.p1(ptr addrspace(1) %p, metadata target("spirv.$TypedPointerType", i32, 1) poison, i32 1)
define spir_func void @ptr(ptr addrspace(1) %p, ptr addrspace(1) %b) {
  %v = load i32, ptr addrspace(1) %b
  %pair = cmpxchg ptr addrspace(1) %p, ptr addrspace(1) null, ptr addrspace(1) %b seq_cst seq_cst
  ret void
}
