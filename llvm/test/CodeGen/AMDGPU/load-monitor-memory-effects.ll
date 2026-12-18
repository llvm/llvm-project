; RUN: llc -mtriple=amdgpu12.50-amd-amdhsa -global-isel=0 < %s | FileCheck %s --check-prefix=GCN
; RUN: llc -mtriple=amdgpu12.50-amd-amdhsa -global-isel=1 < %s | FileCheck %s --check-prefix=GCN

; Acquiring the flag can make writes to the separate payload visible.
@flag = external addrspace(1) global i32, align 4
@payload = external addrspace(1) global i64, align 8

declare i32 @llvm.amdgcn.global.load.monitor.b32.i32(ptr addrspace(1), i32, metadata)
declare i32 @llvm.amdgcn.flat.load.monitor.b32.i32(ptr, i32, metadata)
declare void @llvm.amdgcn.s.monitor.sleep(i16)

define amdgpu_kernel void @guarded_read(ptr addrspace(1) %out) {
; GCN-LABEL: guarded_read:
; GCN: global_load_monitor_b32
; GCN: global_inv
; GCN: s_load_b64 {{.*}} 0x0{{$}}
; GCN: global_store_b64
entry:
  %value = call i32 @llvm.amdgcn.global.load.monitor.b32.i32(ptr addrspace(1) @flag, i32 2, metadata !0)
  %is.nonzero = icmp ne i32 %value, 0
  br i1 %is.nonzero, label %read, label %exit

read:
  %data = load i64, ptr addrspace(1) @payload, align 8
  store i64 %data, ptr addrspace(1) %out, align 8
  br label %exit

exit:
  ret void
}

define amdgpu_kernel void @monitor_then_sleep(ptr %ptr) {
; GCN-LABEL: monitor_then_sleep:
; GCN-NOT: flat_load_monitor_b32
; GCN: s_monitor_sleep
  call i32 @llvm.amdgcn.flat.load.monitor.b32.i32(ptr %ptr, i32 0, metadata !0)
  call void @llvm.amdgcn.s.monitor.sleep(i16 10)
  ret void
}

!0 = !{!"agent-one-as"}
