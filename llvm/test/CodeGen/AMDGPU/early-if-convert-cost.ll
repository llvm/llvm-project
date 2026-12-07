; RUN: llc -stress-early-ifcvt -amdgpu-early-ifcvt=1 -mtriple=amdgpu6.01 < %s | FileCheck -check-prefixes=GCN,SI %s
; RUN: llc -stress-early-ifcvt -amdgpu-early-ifcvt=1 -mtriple=amdgpu7.00 < %s | FileCheck -check-prefixes=GCN,GCNX3 %s
; RUN: llc -stress-early-ifcvt -amdgpu-early-ifcvt=1 -mtriple=amdgpu6.01 -stop-before=machine-scheduler < %s | FileCheck -check-prefix=MIR %s

; FIXME: Most of these cases that don't trigger because of broken cost
; heuristics. Should not need -stress-early-ifcvt

; GCN-LABEL: {{^}}test_vccnz_ifcvt_triangle64:
; GCN: buffer_load_dwordx2 v[[[VAL_LO:[0-9]+]]:[[VAL_HI:[0-9]+]]]
; GCN: v_cmp_neq_f64_e32 vcc, 1.0, v[[[VAL_LO]]:[[VAL_HI]]]
; GCN: v_add_f64 v[[[ADD_LO:[0-9]+]]:[[ADD_HI:[0-9]+]]], v[[[VAL_LO]]:[[VAL_HI]]], v[[[VAL_LO]]:[[VAL_HI]]]
; GCN-DAG: v_cndmask_b32_e32 v[[RESULT_LO:[0-9]+]], v[[ADD_LO]], v[[VAL_LO]], vcc
; GCN-DAG: v_cndmask_b32_e32 v[[RESULT_HI:[0-9]+]], v[[ADD_HI]], v[[VAL_HI]], vcc
; GCN: buffer_store_dwordx2 v[[[RESULT_LO]]:[[RESULT_HI]]]
define amdgpu_kernel void @test_vccnz_ifcvt_triangle64(ptr addrspace(1) %out, ptr addrspace(1) %in) #0 {
entry:
  %v = load volatile double, ptr addrspace(1) %in
  %cc = fcmp oeq double %v, 1.000000e+00
  br i1 %cc, label %if, label %endif

if:
  %u = fadd double %v, %v
  br label %endif

endif:
  %r = phi double [ %v, %entry ], [ %u, %if ]
  store double %r, ptr addrspace(1) %out
  ret void
}

; vcc branch with SGPR inputs
; GCN-LABEL: {{^}}test_vccnz_sgpr_ifcvt_triangle64:
; GCN: v_cmp_neq_f64
; GCN: v_add_f64
; GCN: v_cndmask_b32_e32
; GCN: v_cndmask_b32_e32
define amdgpu_kernel void @test_vccnz_sgpr_ifcvt_triangle64(ptr addrspace(1) %out, ptr addrspace(4) %in) #0 {
entry:
  %v = load double, ptr addrspace(4) %in
  %cc = fcmp oeq double %v, 1.000000e+00
  br i1 %cc, label %if, label %endif

if:
  %u = fadd double %v, %v
  br label %endif

endif:
  %r = phi double [ %v, %entry ], [ %u, %if ]
  store double %r, ptr addrspace(1) %out
  ret void
}

; GCN-LABEL: {{^}}test_vccnz_ifcvt_triangle96:
; GCN: v_cmp_neq_f32_e64 [[CMP:s\[[0-9]+:[0-9]+\]]], s{{[0-9]+}}, 1.0

; GCN: v_add_i32_e32
; GCN: v_add_i32_e32
; GCN: v_add_i32_e32
; GCN: s_mov_b64 vcc, [[CMP]]

; GCN: v_cndmask_b32_e32 v{{[0-9]+}}, v{{[0-9]+}}, v{{[0-9]+}}, vcc
; GCN: v_cndmask_b32_e32 v{{[0-9]+}}, v{{[0-9]+}}, v{{[0-9]+}}, vcc
; GCN: v_cndmask_b32_e32 v{{[0-9]+}}, v{{[0-9]+}}, v{{[0-9]+}}, vcc

; SI-DAG: buffer_store_dwordx2
; SI-DAG: buffer_store_dword v
; GCNX3: buffer_store_dwordx3
define amdgpu_kernel void @test_vccnz_ifcvt_triangle96(ptr addrspace(1) %out, ptr addrspace(1) %in, float %cnd) #0 {
entry:
  %v = load volatile <3 x i32>, ptr addrspace(1) %in
  %cc = fcmp oeq float %cnd, 1.000000e+00
  br i1 %cc, label %if, label %endif

if:
  %u = add <3 x i32> %v, %v
  br label %endif

endif:
  %r = phi <3 x i32> [ %v, %entry ], [ %u, %if ]
  store <3 x i32> %r, ptr addrspace(1) %out
  ret void
}

; GCN-LABEL: {{^}}test_vccnz_ifcvt_triangle128:
; GCN: v_cmp_neq_f32_e64 [[CMP:s\[[0-9]+:[0-9]+\]]], s{{[0-9]+}}, 1.0

; GCN: v_add_i32_e32
; GCN: v_add_i32_e32
; GCN: v_add_i32_e32
; GCN: v_add_i32_e32
; GCN: s_mov_b64 vcc, [[CMP]]

; GCN: v_cndmask_b32_e32 v{{[0-9]+}}, v{{[0-9]+}}, v{{[0-9]+}}, vcc
; GCN: v_cndmask_b32_e32 v{{[0-9]+}}, v{{[0-9]+}}, v{{[0-9]+}}, vcc
; GCN: v_cndmask_b32_e32 v{{[0-9]+}}, v{{[0-9]+}}, v{{[0-9]+}}, vcc
; GCN: v_cndmask_b32_e32 v{{[0-9]+}}, v{{[0-9]+}}, v{{[0-9]+}}, vcc

; GCN: buffer_store_dwordx4
define amdgpu_kernel void @test_vccnz_ifcvt_triangle128(ptr addrspace(1) %out, ptr addrspace(1) %in, float %cnd) #0 {
entry:
  %v = load volatile <4 x i32>, ptr addrspace(1) %in
  %cc = fcmp oeq float %cnd, 1.000000e+00
  br i1 %cc, label %if, label %endif

if:
  %u = add <4 x i32> %v, %v
  br label %endif

endif:
  %r = phi <4 x i32> [ %v, %entry ], [ %u, %if ]
  store <4 x i32> %r, ptr addrspace(1) %out
  ret void
}

; The scheduler sees several implicit uses of one $vcc def. PressureDiffs
; counted $vcc once per use, which failed the expensive checks pressure
; verification. The MIR checks make sure the scheduler input keeps that shape.

; MIR-LABEL: name: test_vccnz_ifcvt_triangle96_func
; MIR: $vcc = COPY %{{[0-9]+}}
; MIR-NEXT: V_ADD_CO_U32_e64
; MIR-NEXT: V_ADD_CO_U32_e64
; MIR-NEXT: V_ADD_CO_U32_e64
; MIR-NEXT: V_CNDMASK_B32_e32 %{{[0-9]+}}, %{{[0-9]+}}, implicit $vcc, implicit $exec
; MIR-NEXT: V_CNDMASK_B32_e32 %{{[0-9]+}}, %{{[0-9]+}}, implicit $vcc, implicit $exec
; MIR-NEXT: V_CNDMASK_B32_e32 %{{[0-9]+}}, %{{[0-9]+}}, implicit $vcc, implicit $exec

; GCN-LABEL: {{^}}test_vccnz_ifcvt_triangle96_func:
; GCN: v_cmp_neq_f32_e64 vcc, s{{[0-9]+}}, 1.0

; GCN: v_add_i32_e64
; GCN: v_add_i32_e64
; GCN: v_add_i32_e64

; GCN: v_cndmask_b32_e32 v{{[0-9]+}}, v{{[0-9]+}}, v{{[0-9]+}}, vcc
; GCN: v_cndmask_b32_e32 v{{[0-9]+}}, v{{[0-9]+}}, v{{[0-9]+}}, vcc
; GCN: v_cndmask_b32_e32 v{{[0-9]+}}, v{{[0-9]+}}, v{{[0-9]+}}, vcc

define <3 x i32> @test_vccnz_ifcvt_triangle96_func(<3 x i32> %v, float inreg %cnd) #0 {
entry:
  %cc = fcmp oeq float %cnd, 1.000000e+00
  br i1 %cc, label %if, label %endif

if:
  %u = add <3 x i32> %v, %v
  br label %endif

endif:
  %r = phi <3 x i32> [ %v, %entry ], [ %u, %if ]
  ret <3 x i32> %r
}

; MIR-LABEL: name: test_vccnz_ifcvt_triangle128_func
; MIR: $vcc = COPY %{{[0-9]+}}
; MIR-NEXT: V_ADD_CO_U32_e64
; MIR-NEXT: V_ADD_CO_U32_e64
; MIR-NEXT: V_ADD_CO_U32_e64
; MIR-NEXT: V_ADD_CO_U32_e64
; MIR-NEXT: V_CNDMASK_B32_e32 %{{[0-9]+}}, %{{[0-9]+}}, implicit $vcc, implicit $exec
; MIR-NEXT: V_CNDMASK_B32_e32 %{{[0-9]+}}, %{{[0-9]+}}, implicit $vcc, implicit $exec
; MIR-NEXT: V_CNDMASK_B32_e32 %{{[0-9]+}}, %{{[0-9]+}}, implicit $vcc, implicit $exec
; MIR-NEXT: V_CNDMASK_B32_e32 %{{[0-9]+}}, %{{[0-9]+}}, implicit $vcc, implicit $exec

; GCN-LABEL: {{^}}test_vccnz_ifcvt_triangle128_func:
; GCN: v_cmp_neq_f32_e64 vcc, s{{[0-9]+}}, 1.0

; GCN: v_add_i32_e64
; GCN: v_add_i32_e64
; GCN: v_add_i32_e64
; GCN: v_add_i32_e64

; GCN: v_cndmask_b32_e32 v{{[0-9]+}}, v{{[0-9]+}}, v{{[0-9]+}}, vcc
; GCN: v_cndmask_b32_e32 v{{[0-9]+}}, v{{[0-9]+}}, v{{[0-9]+}}, vcc
; GCN: v_cndmask_b32_e32 v{{[0-9]+}}, v{{[0-9]+}}, v{{[0-9]+}}, vcc
; GCN: v_cndmask_b32_e32 v{{[0-9]+}}, v{{[0-9]+}}, v{{[0-9]+}}, vcc

define <4 x i32> @test_vccnz_ifcvt_triangle128_func(<4 x i32> %v, float inreg %cnd) #0 {
entry:
  %cc = fcmp oeq float %cnd, 1.000000e+00
  br i1 %cc, label %if, label %endif

if:
  %u = add <4 x i32> %v, %v
  br label %endif

endif:
  %r = phi <4 x i32> [ %v, %entry ], [ %u, %if ]
  ret <4 x i32> %r
}
