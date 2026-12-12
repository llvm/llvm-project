; RUN: llc -mtriple=amdgpu10.10-amd-amdhsa -verify-machineinstrs %s -o - | FileCheck %s

; The callee can write the caller's store address before VSCNT drains.
; CHECK-LABEL: caller:
; CHECK: global_store_byte
; CHECK: s_waitcnt_depctr depctr_vm_vsrc(0)
; CHECK-NEXT: s_swappc_b64

@Global = hidden addrspace(1) global [65536 x i8] zeroinitializer, align 4

define hidden void @caller(ptr addrspace(1) inreg %in, ptr addrspace(1) inreg %out, ptr addrspace(1) inreg %arg, ptr inreg %fn, i32 %t) noinline #0 {
  %idx = zext i32 %t to i64
  %ip = getelementptr i8, ptr addrspace(1) %in, i64 %idx
  %op = getelementptr i8, ptr addrspace(1) %out, i64 %idx
  %data = trunc i32 %t to i8
  %vin = load volatile i8, ptr addrspace(1) %ip
  store i8 %data, ptr addrspace(1) %op
  %c = icmp ne ptr addrspace(1) %arg, null
  br i1 %c, label %invoke, label %done
invoke:
  call void %fn(ptr addrspace(1) inreg %arg, i32 %t, i8 %vin) #0
  br label %done
done:
  ret void
}
define hidden void @callee(ptr addrspace(1) inreg %arg, i32 %t, i8 %val) noinline #0 {
  %idx = zext i32 %t to i64
  %p = getelementptr i8, ptr addrspace(1) @Global, i64 %idx
  %q = getelementptr i8, ptr addrspace(1) %arg, i64 %idx
  store i8 %val, ptr addrspace(1) %p
  store i8 %val, ptr addrspace(1) %q
  ret void
}
attributes #0 = { "amdgpu-no-queue-ptr" "amdgpu-no-dispatch-ptr"  }

define amdgpu_kernel void @driver(ptr addrspace(1) %in, ptr addrspace(1) %out, ptr addrspace(1) %arg) {
  %wi = call i32 @llvm.amdgcn.workitem.id.x()
  call void @caller(ptr addrspace(1) inreg %in, ptr addrspace(1) inreg %out, ptr addrspace(1) inreg %arg, ptr inreg @callee, i32 %wi)
  ret void
}
