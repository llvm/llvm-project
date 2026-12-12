; RUN: llc -mtriple=amdgpu8.03-amd-amdhsa -global-isel -verify-machineinstrs %s -o - | FileCheck %s
; RUN: llc -mtriple=amdgpu8.03-amd-amdhsa -verify-machineinstrs %s -o - | FileCheck %s

; The workgroup release fence waits only on LGKM. The load may access
; global memory while all 15 younger stores go to LDS.
; CHECK-LABEL: disabled_vm:
; CHECK: flat_load_dword [[VM:v[0-9]+]],
; CHECK-COUNT-15: flat_store_dword
; CHECK: s_waitcnt lgkmcnt(0){{$}}
; CHECK: ds_write_b32
; CHECK: s_waitcnt vmcnt(0)
; CHECK-NEXT: flat_store_dword {{.*}}, [[VM]]{{$}}
define void @disabled_vm(ptr %src, ptr %dst, ptr addrspace(3) %flag, ptr addrspace(1) %out) {
  %x = load i32, ptr %src, align 4
  store <15 x i32> zeroinitializer, ptr %dst, align 16
  fence syncscope("workgroup") release
  store i32 1, ptr addrspace(3) %flag
  store i32 %x, ptr addrspace(1) %out
  ret void
}

; The global release store waits only on VM. The load may access LDS
; while all 15 younger stores go to global memory.
; CHECK-LABEL: disabled_lgkm:
; CHECK: flat_load_dword [[LDS:v[0-9]+]],
; CHECK-COUNT-15: flat_store_dword
; CHECK: s_waitcnt vmcnt(0){{$}}
; CHECK: flat_store_dword
; CHECK: s_waitcnt lgkmcnt(0)
; CHECK-NEXT: flat_store_dword {{.*}}, [[LDS]]{{$}}
define void @disabled_lgkm(ptr %src, ptr %dst, ptr addrspace(1) %flag, ptr addrspace(1) %out) {
  %x = load i32, ptr %src, align 4
  store <15 x i32> zeroinitializer, ptr %dst, align 16
  store atomic i32 1, ptr addrspace(1) %flag syncscope("agent-one-as") release, align 4
  store i32 %x, ptr addrspace(1) %out
  ret void
}
