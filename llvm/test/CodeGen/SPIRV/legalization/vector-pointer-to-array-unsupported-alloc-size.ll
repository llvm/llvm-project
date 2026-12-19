; RUN: not llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_ALTERA_arbitrary_precision_integers %s -o - 2>&1 | FileCheck %s

; <9 x i192> occupies 256 bytes, which is not a multiple of the 24 bytes of an
; i192, so no array of i192 has the same size and a pointer to it cannot be
; turned into a pointer to an array.

; CHECK: LLVM ERROR: OpTypeVector with 9 components requires the following SPIR-V extension: SPV_EXT_long_vector

define spir_kernel void @copy(ptr addrspace(1) %src, ptr addrspace(1) %dst) {
  %v = load <9 x i192>, ptr addrspace(1) %src
  store <9 x i192> %v, ptr addrspace(1) %dst
  ret void
}
