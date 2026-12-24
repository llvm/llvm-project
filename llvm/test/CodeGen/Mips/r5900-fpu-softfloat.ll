; RUN: llc -mtriple=mips64el -mcpu=r5900 -show-mc-encoding < %s | FileCheck %s
;
; R5900 FPU does not implement IEEE 754 NaN or infinity. Arithmetic operations
; use software libcall fallbacks by default for IEEE correctness. Hardware FPU
; instructions are used when per-instruction nnan+ninf flags guarantee no NaN
; or infinity inputs/outputs.

define float @test_fadd(float %a, float %b) {
; CHECK-LABEL: test_fadd:
; CHECK: jal __addsf3
  %result = fadd float %a, %b
  ret float %result
}

define float @test_fsub(float %a, float %b) {
; CHECK-LABEL: test_fsub:
; CHECK: jal __subsf3
  %result = fsub float %a, %b
  ret float %result
}

define float @test_fmul(float %a, float %b) {
; CHECK-LABEL: test_fmul:
; CHECK: jal __mulsf3
  %result = fmul float %a, %b
  ret float %result
}

define float @test_fdiv(float %a, float %b) {
; CHECK-LABEL: test_fdiv:
; CHECK: jal __divsf3
  %result = fdiv float %a, %b
  ret float %result
}

define float @test_fsqrt(float %a) {
; CHECK-LABEL: test_fsqrt:
; CHECK: jal sqrtf
  %result = call float @llvm.sqrt.f32(float %a)
  ret float %result
}

; Per-instruction nnan+ninf flags select hardware directly.
define float @test_fadd_nnan_ninf(float %a, float %b) {
; CHECK-LABEL: test_fadd_nnan_ninf:
; CHECK: add.s
  %result = fadd nnan ninf float %a, %b
  ret float %result
}

define float @test_fsub_nnan_ninf(float %a, float %b) {
; CHECK-LABEL: test_fsub_nnan_ninf:
; CHECK: sub.s
  %result = fsub nnan ninf float %a, %b
  ret float %result
}

define float @test_fmul_nnan_ninf(float %a, float %b) {
; CHECK-LABEL: test_fmul_nnan_ninf:
; CHECK: mul.s
  %result = fmul nnan ninf float %a, %b
  ret float %result
}

define float @test_fdiv_nnan_ninf(float %a, float %b) {
; CHECK-LABEL: test_fdiv_nnan_ninf:
; CHECK: div.s
  %result = fdiv nnan ninf float %a, %b
  ret float %result
}

; The R5900 sqrt.s reads its operand from the ft field.
define float @test_fsqrt_nnan_ninf(float %a) {
; CHECK-LABEL: test_fsqrt_nnan_ninf:
; CHECK: sqrt.s $f0, $f12 # encoding: [0x04,0x00,0x0c,0x46]
  %result = call nnan ninf float @llvm.sqrt.f32(float %a)
  ret float %result
}

; Constrained operations always use the libcalls.
define float @test_strict_fadd(float %a, float %b) #0 {
; CHECK-LABEL: test_strict_fadd:
; CHECK: jal __addsf3
  %result = call float @llvm.experimental.constrained.fadd.f32(float %a, float %b, metadata !"round.dynamic", metadata !"fpexcept.strict") #0
  ret float %result
}

define float @test_strict_fsub(float %a, float %b) #0 {
; CHECK-LABEL: test_strict_fsub:
; CHECK: jal __subsf3
  %result = call float @llvm.experimental.constrained.fsub.f32(float %a, float %b, metadata !"round.dynamic", metadata !"fpexcept.strict") #0
  ret float %result
}

define float @test_strict_fmul(float %a, float %b) #0 {
; CHECK-LABEL: test_strict_fmul:
; CHECK: jal __mulsf3
  %result = call float @llvm.experimental.constrained.fmul.f32(float %a, float %b, metadata !"round.dynamic", metadata !"fpexcept.strict") #0
  ret float %result
}

define float @test_strict_fdiv(float %a, float %b) #0 {
; CHECK-LABEL: test_strict_fdiv:
; CHECK: jal __divsf3
  %result = call float @llvm.experimental.constrained.fdiv.f32(float %a, float %b, metadata !"round.dynamic", metadata !"fpexcept.strict") #0
  ret float %result
}

define float @test_strict_fsqrt(float %a) #0 {
; CHECK-LABEL: test_strict_fsqrt:
; CHECK: jal sqrtf
  %result = call float @llvm.experimental.constrained.sqrt.f32(float %a, metadata !"round.dynamic", metadata !"fpexcept.strict") #0
  ret float %result
}

; The FPU has no NaN or invalid exception, and its conversions round toward
; zero, so the constrained compares and conversions use libcalls too.
define i32 @test_strict_fcmp_olt(float %a, float %b) #0 {
; CHECK-LABEL: test_strict_fcmp_olt:
; CHECK: jal __ltsf2
  %cmp = call i1 @llvm.experimental.constrained.fcmp.f32(float %a, float %b, metadata !"olt", metadata !"fpexcept.strict") #0
  %result = zext i1 %cmp to i32
  ret i32 %result
}

define i32 @test_strict_fcmps_uno(float %a, float %b) #0 {
; CHECK-LABEL: test_strict_fcmps_uno:
; CHECK: jal __unordsf2
  %cmp = call i1 @llvm.experimental.constrained.fcmps.f32(float %a, float %b, metadata !"uno", metadata !"fpexcept.strict") #0
  %result = zext i1 %cmp to i32
  ret i32 %result
}

define float @test_strict_sitofp(i32 %a) #0 {
; CHECK-LABEL: test_strict_sitofp:
; CHECK: jal __floatsisf
  %result = call float @llvm.experimental.constrained.sitofp.f32.i32(i32 %a, metadata !"round.dynamic", metadata !"fpexcept.strict") #0
  ret float %result
}

define float @test_strict_uitofp(i32 %a) #0 {
; CHECK-LABEL: test_strict_uitofp:
; CHECK: jal __floatunsisf
  %result = call float @llvm.experimental.constrained.uitofp.f32.i32(i32 %a, metadata !"round.dynamic", metadata !"fpexcept.strict") #0
  ret float %result
}

declare float @llvm.sqrt.f32(float)

attributes #0 = { strictfp }
