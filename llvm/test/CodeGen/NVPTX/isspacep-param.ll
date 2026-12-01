; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_90 | FileCheck %s
; RUN: %if ptxas-sm_90 && ptxas-isa-7.8 %{ llc < %s -mtriple=nvptx64 -mcpu=sm_90 | %ptxas-verify -arch=sm_90 %}
; RUN: llc < %s -mtriple=nvptx64 -mcpu=sm_70 -mattr=+ptx77 | FileCheck %s
; RUN: llc < %s -mtriple=nvptx -mcpu=sm_70 -mattr=+ptx77 | FileCheck %s
; RUN: opt < %s -S -passes='cgscc(function-attrs),nvptx-lower-args' -mtriple=nvptx64 -mcpu=sm_70 -mattr=+ptx77 | FileCheck %s --check-prefix=OPT

declare i1 @llvm.nvvm.isspacep.param(ptr)

; CHECK-LABEL: is_param
define i1 @is_param(ptr %addr) {
; CHECK: isspacep.param
  %v = tail call i1 @llvm.nvvm.isspacep.param(ptr %addr)
  ret i1 %v
}

; Calling llvm.nvvm.isspacep.param must not let FunctionAttrs infer
; captures(none) on a plain byval parameter; otherwise NVPTXLowerArgs would keep
; it in the param address space and isspacep.param would return true.
; OPT-LABEL: define ptx_kernel void @byval_param_check(
; OPT-SAME: ptr addrspace(101) readonly byval({ i32, i32 }) align 4 "nvvm.grid_constant" %gc,
; OPT-SAME: ptr addrspace(101) readonly byval({ i32, i32 }) align 4 %plain1,
; OPT: %plain = alloca { i32, i32 }, align 4
; OPT: call void @llvm.memcpy.p0.p101.i64(ptr align 4 %plain, ptr addrspace(101) align 4 %plain1, i64 8, i1 false)
; OPT: %gc.gen = addrspacecast ptr addrspace(101) %gc to ptr
; OPT: call i1 @llvm.nvvm.isspacep.param(ptr %gc.gen)
; OPT: call i1 @llvm.nvvm.isspacep.param(ptr %plain)
; CHECK-LABEL: byval_param_check
; CHECK: isspacep.param
; CHECK: isspacep.param
define ptx_kernel void @byval_param_check(ptr byval({ i32, i32 }) align 4 "nvvm.grid_constant" %gc, ptr byval({ i32, i32 }) align 4 %plain, ptr %out) {
  %is_gc = call i1 @llvm.nvvm.isspacep.param(ptr %gc)
  %z_gc = zext i1 %is_gc to i32
  store i32 %z_gc, ptr %out, align 4
  %is_plain = call i1 @llvm.nvvm.isspacep.param(ptr %plain)
  %z_plain = zext i1 %is_plain to i32
  %out1 = getelementptr inbounds i32, ptr %out, i64 1
  store i32 %z_plain, ptr %out1, align 4
  ret void
}
