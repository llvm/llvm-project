; RUN: llc -mtriple=amdgpu10.10--amdpal -mattr=+wavefrontsize32 < %s | FileCheck --check-prefixes=CHECK,EMIT -DVERSION=0x4 %s
; RUN: llc -mtriple=amdgpu10.30--amdpal -mattr=+wavefrontsize64 < %s | FileCheck --check-prefixes=CHECK,EMIT -DVERSION=0x4 %s
; RUN: llc -mtriple=amdgpu11.00--amdpal -mattr=+wavefrontsize32 < %s | FileCheck --check-prefixes=CHECK,EMIT -DVERSION=0x6 %s
; RUN: llc -mtriple=amdgpu11.70--amdpal -mattr=+wavefrontsize32 < %s | FileCheck --check-prefixes=CHECK,EMIT -DVERSION=0x6 %s
; RUN: llc -mtriple=amdgpu12.01--amdpal -mattr=+wavefrontsize32 < %s | FileCheck --check-prefixes=CHECK,EMIT -DVERSION=0x9 %s
; RUN: llc -mtriple=amdgpu12.01--amdpal -mattr=+wavefrontsize64 < %s | FileCheck --check-prefixes=CHECK,EMIT -DVERSION=0x9 %s
; RUN: llc -mtriple=amdgpu12.50--amdpal < %s | FileCheck --check-prefixes=CHECK,EMIT -DVERSION=0x9 %s
; RUN: llc -mtriple=amdgpu12.01--amdpal -mattr=+wavefrontsize64 -filetype=obj < %s | llvm-objdump -d --mcpu=gfx1201 - | FileCheck --check-prefix=OBJ %s
; RUN: llc -mtriple=amdgpu12.01--amdpal -mattr=+wavefrontsize64,+dumpcode -filetype=obj < %s | llvm-objcopy --dump-section .AMDGPU.disasm=- - /dev/null | FileCheck --check-prefix=DUMP %s

; There is no s_version before GFX10
; RUN: llc -mtriple=amdgpu9.00--amdpal < %s | FileCheck --check-prefix=NONE %s

; NONE-NOT: s_version

; s_version has to come first, even if something else is inserted at the start
; of the shader, like the s_wqm here.
; CHECK-LABEL: {{^}}ps:
; EMIT-NEXT: s_version [[VERSION]]{{$}}
; CHECK: s_wqm
; OBJ-LABEL: <ps>:
; OBJ-NEXT: s_version UC_VERSION_GFX12 {{.*}} B0800009
; DUMP-LABEL: ps:
; DUMP-NEXT: s_version 0x9 {{.*}} B0800009
define amdgpu_ps float @ps(float %a) #0 {
  %b = fadd float %a, 1.0
  %r = call float @llvm.amdgcn.wqm.f32(float %b)
  ret float %r
}

; CHECK-LABEL: {{^}}cs:
; EMIT-NEXT: s_version [[VERSION]]{{$}}
define amdgpu_cs void @cs() #0 {
  ret void
}

; CHECK-LABEL: {{^}}chain:
; EMIT-NEXT: s_version [[VERSION]]{{$}}
define amdgpu_cs_chain void @chain() #0 {
  ret void
}

; Without the attribute, nothing changes.
; CHECK-LABEL: {{^}}no_attribute:
; CHECK-NOT: s_version
; CHECK: s_endpgm
define amdgpu_cs void @no_attribute() {
  ret void
}

; The attribute is ignored for kernels.
; CHECK-LABEL: {{^}}kernel:
; CHECK-NOT: s_version
; CHECK: s_endpgm
define amdgpu_kernel void @kernel() #0 {
  ret void
}

attributes #0 = { "amdgpu-s-version" }
