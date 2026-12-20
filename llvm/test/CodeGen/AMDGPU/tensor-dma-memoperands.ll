; RUN: llc -global-isel=0 -mtriple=amdgpu12.50 -stop-after=finalize-isel < %s | FileCheck %s
; RUN: llc -global-isel=1 -mtriple=amdgpu12.50 -stop-after=finalize-isel < %s | FileCheck %s

; A tensor transfer gets an unknown-size operand for each side of the data
; transfer. Neither side names an object, even when the descriptor carries
; a real pointer, because integer addresses are not limited to that
; allocation. A descriptor that may also arrive at an atomic barrier gets
; a third, monotonic operand for the barrier in LDS.
;
; The selectors build the descriptor differently, so check only the selected
; transfer, which is the part they share.

declare void @llvm.amdgcn.tensor.load.to.lds(<4 x i32>, <8 x i32>, <4 x i32>, <4 x i32>, <8 x i32>, i32)
declare void @llvm.amdgcn.tensor.store.from.lds(<4 x i32>, <8 x i32>, <4 x i32>, <4 x i32>, <8 x i32>, i32)

; Clearing bit 18 (atomic_barrier_enable) proves the barrier is off. This
; load still goes through the multicast-mask rewrite of the same dword, so
; it also checks that the rewrite doesn't lose the proof.
define amdgpu_ps void @load_barrier_cleared(ptr addrspace(3) inreg %lds, i32 inreg %d0) {
  ; CHECK-LABEL: name: load_barrier_cleared
  ; CHECK: TENSOR_LOAD_TO_LDS_d2 %{{[0-9]+}}, %{{[0-9]+}}, 0, 0, implicit-def{{( dead)?}} $tensorcnt, implicit $exec, implicit $tensorcnt :: (load unknown-size, align 1, addrspace 1), (store unknown-size, align 1, addrspace 3){{$}}
  %addr = ptrtoint ptr addrspace(3) %lds to i32
  %g0 = insertelement <4 x i32> zeroinitializer, i32 %addr, i64 1
  %cleared = and i32 %d0, -262145
  %g1 = insertelement <8 x i32> zeroinitializer, i32 %cleared, i64 0
  call void @llvm.amdgcn.tensor.load.to.lds(<4 x i32> %g0, <8 x i32> %g1, <4 x i32> zeroinitializer, <4 x i32> zeroinitializer, <8 x i32> zeroinitializer, i32 0)
  ret void
}

define amdgpu_ps void @store_barrier_cleared() {
  ; CHECK-LABEL: name: store_barrier_cleared
  ; CHECK: TENSOR_STORE_FROM_LDS_d2 %{{[0-9]+}}, %{{[0-9]+}}, 0, 0, implicit-def{{( dead)?}} $tensorcnt, implicit $exec, implicit $tensorcnt :: (load unknown-size, align 1, addrspace 3), (store unknown-size, align 1, addrspace 1){{$}}
  call void @llvm.amdgcn.tensor.store.from.lds(<4 x i32> zeroinitializer, <8 x i32> zeroinitializer, <4 x i32> zeroinitializer, <4 x i32> zeroinitializer, <8 x i32> zeroinitializer, i32 0)
  ret void
}

; An unknown bit 18 may enable the barrier, so the transfer also carries
; the monotonic barrier operand and stays ordered. The cluster attribute
; only keeps the multicast rewrite out of this case.
define amdgpu_ps void @load_barrier_unknown(i32 inreg %d0) "amdgpu-cluster-dims"="0,0,0" {
  ; CHECK-LABEL: name: load_barrier_unknown
  ; CHECK: TENSOR_LOAD_TO_LDS_d2 %{{[0-9]+}}, %{{[0-9]+}}, 0, 0, implicit-def{{( dead)?}} $tensorcnt, implicit $exec, implicit $tensorcnt :: (load unknown-size, align 1, addrspace 1), (store unknown-size, align 1, addrspace 3), (load store monotonic unknown-size, align 1, addrspace 3){{$}}
  %g1 = insertelement <8 x i32> zeroinitializer, i32 %d0, i64 0
  call void @llvm.amdgcn.tensor.load.to.lds(<4 x i32> zeroinitializer, <8 x i32> %g1, <4 x i32> zeroinitializer, <4 x i32> zeroinitializer, <8 x i32> zeroinitializer, i32 0)
  ret void
}

; A store may arrive at an atomic barrier too. Its barrier operand is a
; second LDS access, after the LDS read and the global write.
define amdgpu_ps void @store_barrier_unknown(i32 inreg %d0) {
  ; CHECK-LABEL: name: store_barrier_unknown
  ; CHECK: TENSOR_STORE_FROM_LDS_d2 %{{[0-9]+}}, %{{[0-9]+}}, 0, 0, implicit-def{{( dead)?}} $tensorcnt, implicit $exec, implicit $tensorcnt :: (load unknown-size, align 1, addrspace 3), (store unknown-size, align 1, addrspace 1), (load store monotonic unknown-size, align 1, addrspace 3){{$}}
  %g1 = insertelement <8 x i32> zeroinitializer, i32 %d0, i64 0
  call void @llvm.amdgcn.tensor.store.from.lds(<4 x i32> zeroinitializer, <8 x i32> %g1, <4 x i32> zeroinitializer, <4 x i32> zeroinitializer, <8 x i32> zeroinitializer, i32 0)
  ret void
}

; A bit 18 that is provably set takes the same path as an unknown one.
define amdgpu_ps void @load_barrier_set(i32 inreg %d0) "amdgpu-cluster-dims"="0,0,0" {
  ; CHECK-LABEL: name: load_barrier_set
  ; CHECK: TENSOR_LOAD_TO_LDS_d2 %{{[0-9]+}}, %{{[0-9]+}}, 0, 0, implicit-def{{( dead)?}} $tensorcnt, implicit $exec, implicit $tensorcnt :: (load unknown-size, align 1, addrspace 1), (store unknown-size, align 1, addrspace 3), (load store monotonic unknown-size, align 1, addrspace 3){{$}}
  %set = or i32 %d0, 262144
  %g1 = insertelement <8 x i32> zeroinitializer, i32 %set, i64 0
  call void @llvm.amdgcn.tensor.load.to.lds(<4 x i32> zeroinitializer, <8 x i32> %g1, <4 x i32> zeroinitializer, <4 x i32> zeroinitializer, <8 x i32> zeroinitializer, i32 0)
  ret void
}
