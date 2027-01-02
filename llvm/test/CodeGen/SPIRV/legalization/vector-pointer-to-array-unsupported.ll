; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown %s -o - 2>&1 | FileCheck %s

; The elements of <9 x i1> are not laid out as the elements of an array, so a
; pointer to it cannot be turned into a pointer to an array.

; CHECK: LLVM ERROR: OpTypeVector with 9 components requires the following SPIR-V extension: SPV_EXT_long_vector

define spir_kernel void @copy(ptr addrspace(1) %src, ptr addrspace(1) %dst) {
  %v = load <9 x i1>, ptr addrspace(1) %src
  store <9 x i1> %v, ptr addrspace(1) %dst
  ret void
}
