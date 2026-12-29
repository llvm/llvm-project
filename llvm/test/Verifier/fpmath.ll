; RUN: not llvm-as < %s 2>&1 | FileCheck %s

define void @fpmath1(i32 %i, float %f, <2 x float> %g, ptr %p, <2 x i1> %m, <vscale x 4 x i1> %pg) {
  %s = add i32 %i, %i, !fpmath !0
; CHECK: fpmath requires a floating point result!
  %t = fadd float %f, %f, !fpmath !1
; CHECK: fpmath takes one operand!
  %u = fadd float %f, %f, !fpmath !2
; CHECK: fpmath takes one operand!
  %v = fadd float %f, %f, !fpmath !3
; CHECK: invalid fpmath accuracy!
  %w = fadd float %f, %f, !fpmath !0
; Above line is correct.
  %w2 = fadd <2 x float> %g, %g, !fpmath !0
; Above line is correct.
  %x = fadd float %f, %f, !fpmath !4
; CHECK: fpmath accuracy not a positive number!
  %y = fadd float %f, %f, !fpmath !5
; CHECK: fpmath accuracy not a positive number!
  %z = fadd float %f, %f, !fpmath !6
; CHECK: fpmath accuracy not a positive number!
  %double.fpmath = fadd float %f, %f, !fpmath !7
; CHECK: fpmath accuracy must have float type
  %load = load float, ptr %p, !fpmath !0
; CHECK: fpmath metadata is not for loads or readonly intrinsic calls
  %masked.load = call <2 x float> @llvm.masked.load.v2f32.p0(ptr %p, <2 x i1> %m, <2 x float> %g), !fpmath !0
; CHECK: fpmath metadata is not for loads or readonly intrinsic calls
  %ld1 = call <vscale x 4 x float> @llvm.aarch64.sve.ld1.nxv4f32(<vscale x 4 x i1> %pg, ptr %p), !fpmath !0
; CHECK: fpmath metadata is not for loads or readonly intrinsic calls
  %sqrt = call float @llvm.sqrt.f32(float %f), !fpmath !0
; Above line is correct.
  ret void
}

!0 = !{ float 1.0 }
!1 = !{ }
!2 = !{ float 1.0, float 1.0 }
!3 = !{ i32 1 }
!4 = !{ float -1.0 }
!5 = !{ float 0.0 }
!6 = !{ float 0x7FFFFFFF00000000 }
!7 = !{ double 1.0 }
