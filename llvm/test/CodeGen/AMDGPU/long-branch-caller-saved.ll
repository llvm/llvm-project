; RUN: llc -mtriple=amdgpu9.42-amd-amdhsa -amdgpu-s-branch-bits=5 -verify-machineinstrs %s -o - | FileCheck %s --check-prefix=GFX9
; RUN: llc -mtriple=amdgpu10.10-amd-amdhsa -amdgpu-s-branch-bits=5 -verify-machineinstrs %s -o - | FileCheck %s --check-prefix=GFX10

; A long jump immediately after an indirect call must use a caller-saved
; pair. Call regmask clobbers need not rule out unused low registers.
; GFX9-LABEL: helper:
; GFX9: s_swappc_b64
; GFX9: s_getpc_b64 s[{{[0-2]?[0-9]}}:
; GFX9-LABEL: k:
; GFX10-LABEL: helper:
; GFX10: s_swappc_b64
; GFX10: s_waitcnt_depctr depctr_vm_vsrc(0)
; GFX10-NEXT: s_getpc_b64
; GFX10-LABEL: k:

define hidden void @leaf() noinline {
  call void @llvm.amdgcn.s.sleep(i32 2)
  ret void
}
define hidden void @helper(i32 inreg %c, ptr inreg %fn) noinline {
  %test = icmp eq i32 %c, 1
  br i1 %test, label %left, label %right
left:
  call void %fn()
  br label %done
right:
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  br label %done
done:
  ret void
}
define amdgpu_kernel void @k(i32 %select) {
  call void @helper(i32 inreg %select, ptr inreg @leaf)
  ret void
}
