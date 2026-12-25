; RUN: llc -global-isel=0 -O0 -mtriple=amdgpu12.50 -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -global-isel=1 -O0 -mtriple=amdgpu12.50 -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -global-isel=0 -O2 -mtriple=amdgpu12.50 -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -global-isel=1 -O2 -mtriple=amdgpu12.50 -verify-machineinstrs < %s | FileCheck %s

; src_flat_scratch_base and the aperture registers do not change during the
; execution of the wave. Passing the value read from one of them back to an
; inline asm input constrained to the same register, untied or tied, leaves the
; register unchanged, so no write to it is emitted. Registers that do change,
; such as src_scc, are diagnosed instead, see
; inline-asm-read-only-reg-input-err.ll.

; CHECK-LABEL: {{^}}read_src_flat_scratch_base_lo:
; CHECK-NOT: src_flat_scratch_base_lo,
; CHECK: ; use src_flat_scratch_base_lo
define amdgpu_ps void @read_src_flat_scratch_base_lo() {
  %v = call i32 @llvm.read_register.i32(metadata !0)
  call void asm sideeffect "; use $0", "{src_flat_scratch_base_lo}"(i32 %v)
  ret void
}

; CHECK-LABEL: {{^}}tied_read_src_flat_scratch_base_lo:
; CHECK-NOT: src_flat_scratch_base_lo,
; CHECK: ; def src_flat_scratch_base_lo
define amdgpu_ps i32 @tied_read_src_flat_scratch_base_lo() {
  %v = call i32 @llvm.read_register.i32(metadata !0)
  %r = call i32 asm sideeffect "; def $0", "={src_flat_scratch_base_lo},0"(i32 %v)
  ret i32 %r
}

; CHECK-LABEL: {{^}}asm_read_src_flat_scratch_base_hi:
; CHECK-NOT: src_flat_scratch_base_hi,
; CHECK: ; def src_flat_scratch_base_hi
; CHECK-NOT: src_flat_scratch_base_hi,
; CHECK: ; use src_flat_scratch_base_hi
; CHECK-NOT: src_flat_scratch_base_hi,
; CHECK: ; def src_flat_scratch_base_hi
define amdgpu_ps i32 @asm_read_src_flat_scratch_base_hi() {
  %v = call i32 asm sideeffect "; def $0", "={src_flat_scratch_base_hi}"()
  call void asm sideeffect "; use $0", "{src_flat_scratch_base_hi}"(i32 %v)
  %r = call i32 asm sideeffect "; def $0", "={src_flat_scratch_base_hi},0"(i32 %v)
  ret i32 %r
}

; CHECK-LABEL: {{^}}tied_src_shared_base:
; CHECK-NOT: src_shared_base,
; CHECK: ; def src_shared_base
; CHECK-NOT: src_shared_base,
; CHECK: ; def src_shared_base
define amdgpu_ps i64 @tied_src_shared_base() {
  %v = call i64 asm sideeffect "; def $0", "={src_shared_base}"()
  %r = call i64 asm sideeffect "; def $0", "={src_shared_base},0"(i64 %v)
  ret i64 %r
}

; CHECK-LABEL: {{^}}input_src_private_limit:
; CHECK-NOT: src_private_limit,
; CHECK: ; def src_private_limit
; CHECK-NOT: src_private_limit,
; CHECK: ; use src_private_limit
define amdgpu_ps void @input_src_private_limit() {
  %v = call i64 asm sideeffect "; def $0", "={src_private_limit}"()
  call void asm sideeffect "; use $0", "{src_private_limit}"(i64 %v)
  ret void
}

; src_flat_scratch_base is named src_flat_scratch_base_lo in a 64-bit context.

; CHECK-LABEL: {{^}}tied_read_src_flat_scratch_base:
; CHECK-NOT: src_flat_scratch_base_lo,
; CHECK: ; def src_flat_scratch_base_lo
define amdgpu_ps i64 @tied_read_src_flat_scratch_base() {
  %v = call i64 @llvm.read_register.i64(metadata !1)
  %r = call i64 asm sideeffect "; def $0", "={src_flat_scratch_base_lo},0"(i64 %v)
  ret i64 %r
}

; CHECK-LABEL: {{^}}two_tied_read:
; CHECK-NOT: src_flat_scratch_base_{{lo|hi}},
; CHECK: ; def src_flat_scratch_base_lo, src_flat_scratch_base_hi
define amdgpu_ps void @two_tied_read() {
  %lo = call i32 @llvm.read_register.i32(metadata !0)
  %hi = call i32 @llvm.read_register.i32(metadata !2)
  %r = call { i32, i32 } asm sideeffect "; def $0, $1", "={src_flat_scratch_base_lo},={src_flat_scratch_base_hi},0,1"(i32 %lo, i32 %hi)
  ret void
}

declare i32 @llvm.read_register.i32(metadata)
declare i64 @llvm.read_register.i64(metadata)

!0 = !{!"src_flat_scratch_base_lo"}
!1 = !{!"src_flat_scratch_base"}
!2 = !{!"src_flat_scratch_base_hi"}
