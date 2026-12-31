; RUN: opt -mtriple=amdgpu9.42-amd-amdhsa -passes=amdgpu-lower-kernel-arguments,load-store-vectorizer,simplifycfg,instcombine -S %s -o %t.pre.ll
; RUN: FileCheck %s --check-prefix=BEFORE < %t.pre.ll
; RUN: opt -mtriple=amdgpu9.42-amd-amdhsa -passes=gvn -S %t.pre.ll -o %t.ll
; RUN: FileCheck %s --check-prefix=IR < %t.ll
; RUN: opt -mtriple=amdgpu9.42-amd-amdhsa -aa-pipeline=amdgpu-aa -passes=aa-eval -print-all-alias-modref-info -disable-output %t.ll 2>&1 | FileCheck %s --check-prefix=AA
; RUN: llc -mtriple=amdgpu9.42-amd-amdhsa -O3 -verify-machineinstrs -o - %t.ll | FileCheck %s --check-prefix=ASM
; RUN: opt -mtriple=amdgpu9.42-amd-amdhsa -passes=simplifycfg,instcombine -S %s -o %t.source-eq.ll
; RUN: FileCheck %s --check-prefix=EARLY < %t.source-eq.ll
; RUN: opt -mtriple=amdgpu9.42-amd-amdhsa -passes=amdgpu-lower-kernel-arguments,load-store-vectorizer,instcombine,gvn -S %t.source-eq.ll -o %t.early-gvn.ll
; RUN: llc -mtriple=amdgpu9.42-amd-amdhsa -O3 -verify-machineinstrs %t.early-gvn.ll -o - | FileCheck %s --check-prefix=ASM

; EARLY-LABEL: define amdgpu_kernel void @equal_addresses(
; EARLY: icmp eq i64 %u, %x
; EARLY: icmp eq i64 %v, %y

; BEFORE-LABEL: define amdgpu_kernel void @equal_addresses(
; BEFORE: [[RAW:%[^ ]+]] = load <2 x i64>, ptr addrspace(1)
; BEFORE: [[U:%[^ ]+]] = extractelement <2 x i64> [[RAW]], i64 0
; BEFORE: [[V:%[^ ]+]] = extractelement <2 x i64> [[RAW]], i64 1
; BEFORE: icmp eq i64 {{%[^,]+}}, [[U]]
; BEFORE: icmp eq i64 {{%[^,]+}}, [[V]]
; BEFORE: %pu = inttoptr i64 [[U]] to ptr addrspace(1)
; BEFORE: %pv = inttoptr i64 [[V]] to ptr addrspace(1)
; IR-LABEL: define amdgpu_kernel void @equal_addresses(
; IR: [[SLOTS:%[^ ]+]] = load <3 x i64>, ptr addrspace(4)
; IR: [[X:%[^ ]+]] = extractelement <3 x i64> [[SLOTS]], i64 0
; IR: [[Y:%[^ ]+]] = extractelement <3 x i64> [[SLOTS]], i64 1
; IR: icmp eq i64 [[X]],
; IR: icmp eq i64 [[Y]],
; IR: %pu = inttoptr i64 [[X]] to ptr addrspace(1)
; IR: %pv = inttoptr i64 [[Y]] to ptr addrspace(1)
; AA-LABEL: Function: equal_addresses
; AA: MayAlias:{{.*}}i8 addrspace(1)* %pu, i8 addrspace(1)* %pv
; ASM-LABEL: equal_addresses:
; ASM: global_load_dwordx4
; ASM-NOT: global_load_dwordx4
; ASM: global_store_dwordx4
; ASM: global_load_dwordx4
; ASM: global_store_dwordx4

target triple = "amdgcn-amd-amdhsa"

; The two formals supply comparison values only. If %u = %v + 16, the
; first memcpy store supplies the second memcpy load. Both copies are valid.
; After lowering, SimplifyCFG and InstCombine turn the switches into address
; comparisons. GVN substitutes both formal addresses inside the true block.
define amdgpu_kernel void @equal_addresses(ptr addrspace(1) noalias %arg0,
                                         ptr addrspace(1) noalias %arg1,
                                         ptr addrspace(1) %raw) {
  %x = ptrtoint ptr addrspace(1) %arg0 to i64
  %y = ptrtoint ptr addrspace(1) %arg1 to i64
  %save = getelementptr i64, ptr addrspace(1) %raw, i64 2
  store i64 %y, ptr addrspace(1) %save
  %raw1 = getelementptr i64, ptr addrspace(1) %raw, i64 1
  %u = load i64, ptr addrspace(1) %raw
  %v = load i64, ptr addrspace(1) %raw1
  %delta0 = xor i64 %x, %u
  switch i64 %delta0, label %end [i64 0, label %next]

next:
  %delta1 = xor i64 %y, %v
  switch i64 %delta1, label %end [i64 0, label %both]

both:
  %pu = inttoptr i64 %u to ptr addrspace(1)
  %pv = inttoptr i64 %v to ptr addrspace(1)
  store i8 1, ptr addrspace(1) %pu
  %probe = load i8, ptr addrspace(1) %pv
  store i8 %probe, ptr addrspace(1) %raw
  %pd = getelementptr i8, ptr addrspace(1) %pu, i64 16
  %ps = getelementptr i8, ptr addrspace(1) %pv, i64 16
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 16 %pu, ptr addrspace(1) align 16 %pv, i64 16, i1 false)
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 16 %pd, ptr addrspace(1) align 16 %ps, i64 16, i1 false)
  br label %end

end:
  ret void
}

; AA-LABEL: Function: formal_addresses
; AA: MayAlias:{{.*}}i8 addrspace(1)* %{{[0-9]+}}, i8 addrspace(1)* %{{[0-9]+}}
define amdgpu_kernel void @formal_addresses(ptr addrspace(1) noalias %dst, ptr addrspace(1) noalias %src) {
  %v = load volatile i8, ptr addrspace(1) %src
  store volatile i8 %v, ptr addrspace(1) %dst
  ret void
}
