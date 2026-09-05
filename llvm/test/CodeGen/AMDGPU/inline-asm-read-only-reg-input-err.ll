; RUN: not llc -global-isel=0 -O0 -mtriple=amdgpu9.00 -verify-machineinstrs -filetype=null < %s 2>&1 | FileCheck --implicit-check-not=error: %s
; RUN: not llc -global-isel=1 -O0 -mtriple=amdgpu9.00 -verify-machineinstrs -filetype=null < %s 2>&1 | FileCheck --implicit-check-not=error: %s
; RUN: not llc -global-isel=0 -O2 -mtriple=amdgpu9.00 -verify-machineinstrs -filetype=null < %s 2>&1 | FileCheck --implicit-check-not=error: %s
; RUN: not llc -global-isel=1 -O2 -mtriple=amdgpu9.00 -verify-machineinstrs -filetype=null < %s 2>&1 | FileCheck --implicit-check-not=error: %s
; RUN: not llc -global-isel=0 -O0 -mtriple=amdgpu12.50 -verify-machineinstrs -filetype=null < %s 2>&1 | FileCheck --implicit-check-not=error: %s
; RUN: not llc -global-isel=1 -O0 -mtriple=amdgpu12.50 -verify-machineinstrs -filetype=null < %s 2>&1 | FileCheck --implicit-check-not=error: %s
; RUN: not llc -global-isel=0 -O2 -mtriple=amdgpu12.50 -verify-machineinstrs -filetype=null < %s 2>&1 | FileCheck --implicit-check-not=error: %s
; RUN: not llc -global-isel=1 -O2 -mtriple=amdgpu12.50 -verify-machineinstrs -filetype=null < %s 2>&1 | FileCheck --implicit-check-not=error: %s

; An inline asm input constrained to a read-only source register would have to
; be copied into that register, which cannot be encoded as a destination.

; CHECK: error: <unknown>:0:0: cannot write to read-only register "src_scc" for inline asm
define amdgpu_ps i32 @input_src_scc(i32 inreg %a) {
  %r = call i32 asm "; def $0, use $1", "=s,{src_scc}"(i32 %a)
  ret i32 %r
}

; CHECK: error: <unknown>:0:0: cannot write to read-only register "src_scc" for inline asm
define amdgpu_ps i32 @input_src_scc_vgpr(i32 %a) {
  %r = call i32 asm "; def $0, use $1", "=s,{src_scc}"(i32 %a)
  ret i32 %r
}

; CHECK: error: <unknown>:0:0: cannot write to read-only register "src_pops_exiting_wave_id" for inline asm
define amdgpu_ps i32 @input_src_pops_exiting_wave_id(i32 inreg %a) {
  %r = call i32 asm "; def $0, use $1", "=s,{src_pops_exiting_wave_id}"(i32 %a)
  ret i32 %r
}

; CHECK: error: <unknown>:0:0: cannot write to read-only register "src_flat_scratch_base_lo" for inline asm
define amdgpu_ps i32 @input_src_flat_scratch_base_lo(i32 inreg %a) {
  %r = call i32 asm "; def $0, use $1", "=s,{src_flat_scratch_base_lo}"(i32 %a)
  ret i32 %r
}

; An input tied to an output in a read-only register has to be placed in that
; register too.

; CHECK: error: <unknown>:0:0: cannot write to read-only register "src_vccz" for inline asm
define amdgpu_ps i32 @tied_src_vccz(i32 inreg %a) {
  %r = call i32 asm sideeffect "; def $0", "={src_vccz},0"(i32 %a)
  ret i32 %r
}

; CHECK: error: <unknown>:0:0: cannot write to read-only register "src_scc" for inline asm
define amdgpu_ps i32 @tied_src_scc(i32 inreg %a) {
  %r = call i32 asm sideeffect "; def $0", "={src_scc},0"(i32 %a)
  ret i32 %r
}

; CHECK: error: <unknown>:0:0: cannot write to read-only register "src_flat_scratch_base_lo" for inline asm
define amdgpu_ps i32 @tied_src_flat_scratch_base_lo(i32 inreg %a) {
  %r = call i32 asm sideeffect "; def $0", "={src_flat_scratch_base_lo},0"(i32 %a)
  ret i32 %r
}

; src_scc changes, so a value read from it earlier may differ from its current
; value: here the second asm clobbers SCC. Passing the old value back is a
; write, untied or tied.

; CHECK: error: <unknown>:0:0: cannot write to read-only register "src_scc" for inline asm
define amdgpu_ps i32 @src_scc_round_trip() {
  %v = call i32 asm sideeffect "s_cmp_eq_u32 s0, s0", "={src_scc},~{scc}"()
  call void asm sideeffect "s_cmp_lg_u32 s0, s0", "~{scc}"()
  %r = call i32 asm sideeffect "; def $0, use $1", "=s,{src_scc}"(i32 %v)
  ret i32 %r
}

; CHECK: error: <unknown>:0:0: cannot write to read-only register "src_scc" for inline asm
define amdgpu_ps i32 @tied_src_scc_round_trip() {
  %v = call i32 asm sideeffect "s_cmp_eq_u32 s0, s0", "={src_scc},~{scc}"()
  call void asm sideeffect "s_cmp_lg_u32 s0, s0", "~{scc}"()
  %r = call i32 asm sideeffect "; def $0", "={src_scc},0"(i32 %v)
  ret i32 %r
}

; A value read from one read-only register is a write to another one.

; CHECK: error: <unknown>:0:0: cannot write to read-only register "src_flat_scratch_base_lo" for inline asm
define amdgpu_ps void @src_flat_scratch_base_hi_to_lo() {
  %v = call i32 asm sideeffect "; def $0", "={src_flat_scratch_base_hi}"()
  call void asm sideeffect "; use $0", "{src_flat_scratch_base_lo}"(i32 %v)
  ret void
}

; CHECK: error: <unknown>:0:0: cannot write to read-only register "src_flat_scratch_base_lo" for inline asm
define amdgpu_ps i32 @tied_src_flat_scratch_base_hi_to_lo() {
  %v = call i32 asm sideeffect "; def $0", "={src_flat_scratch_base_hi}"()
  %r = call i32 asm sideeffect "; def $0", "={src_flat_scratch_base_lo},0"(i32 %v)
  ret i32 %r
}

; 64-bit read-only registers: the aperture registers and src_flat_scratch_base,
; which is named src_flat_scratch_base_lo in a 64-bit context.

; CHECK: error: <unknown>:0:0: cannot write to read-only register "src_shared_limit" for inline asm
define amdgpu_ps i64 @tied_src_shared_limit(i64 inreg %a) {
  %r = call i64 asm sideeffect "; def $0", "={src_shared_limit},0"(i64 %a)
  ret i64 %r
}

; CHECK: error: <unknown>:0:0: cannot write to read-only register "src_private_base" for inline asm
define amdgpu_ps void @input_src_private_base(i64 inreg %a) {
  call void asm sideeffect "; use $0", "{src_private_base}"(i64 %a)
  ret void
}

; CHECK: error: <unknown>:0:0: cannot write to read-only register "src_flat_scratch_base" for inline asm
define amdgpu_ps i64 @tied_src_flat_scratch_base(i64 inreg %a) {
  %r = call i64 asm sideeffect "; def $0", "={src_flat_scratch_base_lo},0"(i64 %a)
  ret i64 %r
}

; CHECK: error: <unknown>:0:0: cannot write to read-only register "src_flat_scratch_base" for inline asm
define amdgpu_ps void @input_src_flat_scratch_base(i64 inreg %a) {
  call void asm sideeffect "; use $0", "{src_flat_scratch_base_lo}"(i64 %a)
  ret void
}

; Each of two tied inputs is diagnosed.

; CHECK: error: <unknown>:0:0: cannot write to read-only register "src_flat_scratch_base_lo" for inline asm
; CHECK: error: <unknown>:0:0: cannot write to read-only register "src_flat_scratch_base_hi" for inline asm
define amdgpu_ps void @two_tied(i32 inreg %a, i32 inreg %b) {
  %r = call { i32, i32 } asm sideeffect "; def $0, $1", "={src_flat_scratch_base_lo},={src_flat_scratch_base_hi},0,1"(i32 %a, i32 %b)
  ret void
}

; The low half of src_flat_scratch_base holds the value of
; src_flat_scratch_base_lo, but only a value read from the same register,
; without a subregister, is recognized as unchanged, so this is diagnosed
; conservatively.

; CHECK: error: <unknown>:0:0: cannot write to read-only register "src_flat_scratch_base_lo" for inline asm
define amdgpu_ps void @trunc_of_src_flat_scratch_base() {
  %v = call i64 asm sideeffect "; def $0", "={src_flat_scratch_base_lo}"()
  %t = trunc i64 %v to i32
  call void asm sideeffect "; use $0", "{src_flat_scratch_base_lo}"(i32 %t)
  ret void
}

; A read-only register can still be an inline asm output.
define amdgpu_ps i32 @output_src_scc() {
  %r = call i32 asm "; def $0", "={src_scc}"()
  ret i32 %r
}
