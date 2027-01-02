; RUN: not llc -mtriple=amdgpu9.00-amd-amdhsa -filetype=null %s 2>&1 | FileCheck %s

; CHECK: error: unsupported atomic load: target supports atomics up to 8 bytes, but this atomic accesses 16 bytes
define i128 @test_load_i128(ptr %p) nounwind {
  %ld = load atomic i128, ptr %p seq_cst, align 16
  ret i128 %ld
}

; CHECK: error: unsupported atomic store: target supports atomics up to 8 bytes, but this atomic accesses 16 bytes
define void @test_store_i128(ptr %p, i128 %val) nounwind {
  store atomic i128 %val, ptr %p seq_cst, align 16
  ret void
}

; CHECK: error: unsupported cmpxchg: target supports atomics up to 8 bytes, but this atomic accesses 16 bytes
define { i128, i1 } @cmpxchg_i128(ptr %p, i128 %cmp, i128 %val) nounwind {
  %ret = cmpxchg ptr %p, i128 %cmp, i128 %val seq_cst monotonic
  ret { i128, i1 } %ret
}

; CHECK: error: unsupported atomicrmw xchg: target supports atomics up to 8 bytes, but this atomic accesses 16 bytes
define i128 @atomicrmw_xchg_i128(ptr %p, i128 %val) nounwind {
  %ret = atomicrmw xchg ptr %p, i128 %val seq_cst
  ret i128 %ret
}

; CHECK: error: unsupported atomicrmw xchg: instruction alignment 4 is smaller than the required 8-byte alignment for this atomic operation
define i64 @atomicrmw_xchg_i64_align4(ptr %p, i64 %val) nounwind {
  %ret = atomicrmw xchg ptr %p, i64 %val seq_cst, align 4
  ret i64 %ret
}

; CHECK: error: unsupported atomicrmw fadd: instruction alignment 4 is smaller than the required 8-byte alignment for this atomic operation
define double @atomicrmw_fadd_f64_align4(ptr %p, double %val) nounwind {
  %ret = atomicrmw fadd ptr %p, double %val seq_cst, align 4
  ret double %ret
}

; CHECK: error: unsupported atomicrmw fadd: instruction alignment 4 is smaller than the required 16-byte alignment for this atomic operation; target supports atomics up to 8 bytes, but this atomic accesses 16 bytes
define fp128 @atomicrmw_fadd_f128_align4(ptr %p, fp128 %val) nounwind {
  %ret = atomicrmw fadd ptr %p, fp128 %val seq_cst, align 4
  ret fp128 %ret
}

; CHECK: error: unsupported atomicrmw fadd: target supports atomics up to 8 bytes, but this atomic accesses 16 bytes
define fp128 @atomicrmw_fadd_f128(ptr %p, fp128 %val) nounwind {
  %ret = atomicrmw fadd ptr %p, fp128 %val seq_cst, align 16
  ret fp128 %ret
}

; CHECK: error: unsupported atomicrmw fadd: instruction alignment 2 is smaller than the required 4-byte alignment for this atomic operation
define <2 x half> @test_atomicrmw_fadd_v2f16_global_agent_align2(ptr addrspace(1) %ptr, <2 x half> %value) {
  %res = atomicrmw fadd ptr addrspace(1) %ptr, <2 x half> %value syncscope("agent") seq_cst, align 2
  ret <2 x half> %res
}

; The atomic optimizer must not build cross-lane operations around this,
; since they'd survive the diagnostic and crash selection.
; CHECK: error: unsupported atomicrmw add: target supports atomics up to 8 bytes, but this atomic accesses 16 bytes
define amdgpu_kernel void @uniform_global_atomicrmw_add_i128(ptr addrspace(1) %ptr, ptr addrspace(1) %out) {
  %old = atomicrmw add ptr addrspace(1) %ptr, i128 1 seq_cst, align 16
  store i128 %old, ptr addrspace(1) %out, align 16
  ret void
}
