; RUN: opt < %s -passes=simplifycfg,instcombine -S | FileCheck %s
;

; ModuleID = 'apf.c'
target datalayout = "e-p:32:32:32-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:32:64-f32:32:32-f64:32:64-v64:64:64-v128:128:128-a0:0:64-f80:128:128"
target triple = "i386-apple-darwin9.6"
@"\01LC" = internal constant [4 x i8] c"%f\0A\00"		; <ptr> [#uses=1]

; CHECK-LABEL: define{{.*}} @foo1(
; CHECK: @printf({{.*}}, double +qnan)
define void @foo1() nounwind {
entry:
	%y = alloca float		; <ptr> [#uses=2]
	%x = alloca float		; <ptr> [#uses=2]
	%"alloca point" = bitcast i32 0 to i32		; <i32> [#uses=0]
	store float +inf, ptr %x, align 4
	store float +qnan, ptr %y, align 4
	%0 = load float, ptr %y, align 4		; <float> [#uses=1]
	%1 = fpext float %0 to double		; <double> [#uses=1]
	%2 = load float, ptr %x, align 4		; <float> [#uses=1]
	%3 = fpext float %2 to double		; <double> [#uses=1]
	%4 = frem double %3, %1		; <double> [#uses=1]
	%5 = call i32 (ptr, ...) @printf(ptr @"\01LC", double %4) nounwind		; <i32> [#uses=0]
	br label %return

return:		; preds = %entry
	ret void
}

declare i32 @printf(ptr, ...) nounwind

; CHECK-LABEL: define{{.*}} @foo2(
; CHECK: @printf({{.*}}, double +qnan)
define void @foo2() nounwind {
entry:
	%y = alloca float		; <ptr> [#uses=2]
	%x = alloca float		; <ptr> [#uses=2]
	%"alloca point" = bitcast i32 0 to i32		; <i32> [#uses=0]
	store float +inf, ptr %x, align 4
	store float 0.000000e+00, ptr %y, align 4
	%0 = load float, ptr %y, align 4		; <float> [#uses=1]
	%1 = fpext float %0 to double		; <double> [#uses=1]
	%2 = load float, ptr %x, align 4		; <float> [#uses=1]
	%3 = fpext float %2 to double		; <double> [#uses=1]
	%4 = frem double %3, %1		; <double> [#uses=1]
	%5 = call i32 (ptr, ...) @printf(ptr @"\01LC", double %4) nounwind		; <i32> [#uses=0]
	br label %return

return:		; preds = %entry
	ret void
}

; CHECK-LABEL: define{{.*}} @foo3(
; CHECK: @printf({{.*}}, double +qnan)
define void @foo3() nounwind {
entry:
	%y = alloca float		; <ptr> [#uses=2]
	%x = alloca float		; <ptr> [#uses=2]
	%"alloca point" = bitcast i32 0 to i32		; <i32> [#uses=0]
	store float +inf, ptr %x, align 4
	store float 3.500000e+00, ptr %y, align 4
	%0 = load float, ptr %y, align 4		; <float> [#uses=1]
	%1 = fpext float %0 to double		; <double> [#uses=1]
	%2 = load float, ptr %x, align 4		; <float> [#uses=1]
	%3 = fpext float %2 to double		; <double> [#uses=1]
	%4 = frem double %3, %1		; <double> [#uses=1]
	%5 = call i32 (ptr, ...) @printf(ptr @"\01LC", double %4) nounwind		; <i32> [#uses=0]
	br label %return

return:		; preds = %entry
	ret void
}

; CHECK-LABEL: define{{.*}} @foo4(
; CHECK: @printf({{.*}}, double +qnan)
define void @foo4() nounwind {
entry:
	%y = alloca float		; <ptr> [#uses=2]
	%x = alloca float		; <ptr> [#uses=2]
	%"alloca point" = bitcast i32 0 to i32		; <i32> [#uses=0]
	store float +inf, ptr %x, align 4
	store float +inf, ptr %y, align 4
	%0 = load float, ptr %y, align 4		; <float> [#uses=1]
	%1 = fpext float %0 to double		; <double> [#uses=1]
	%2 = load float, ptr %x, align 4		; <float> [#uses=1]
	%3 = fpext float %2 to double		; <double> [#uses=1]
	%4 = frem double %3, %1		; <double> [#uses=1]
	%5 = call i32 (ptr, ...) @printf(ptr @"\01LC", double %4) nounwind		; <i32> [#uses=0]
	br label %return

return:		; preds = %entry
	ret void
}

; CHECK-LABEL: define{{.*}} @foo5(
; CHECK: @printf({{.*}}, double +qnan)
define void @foo5() nounwind {
entry:
	%y = alloca float		; <ptr> [#uses=2]
	%x = alloca float		; <ptr> [#uses=2]
	%"alloca point" = bitcast i32 0 to i32		; <i32> [#uses=0]
	store float +qnan, ptr %x, align 4
	store float +inf, ptr %y, align 4
	%0 = load float, ptr %y, align 4		; <float> [#uses=1]
	%1 = fpext float %0 to double		; <double> [#uses=1]
	%2 = load float, ptr %x, align 4		; <float> [#uses=1]
	%3 = fpext float %2 to double		; <double> [#uses=1]
	%4 = frem double %3, %1		; <double> [#uses=1]
	%5 = call i32 (ptr, ...) @printf(ptr @"\01LC", double %4) nounwind		; <i32> [#uses=0]
	br label %return

return:		; preds = %entry
	ret void
}

; CHECK-LABEL: define{{.*}} @foo6(
; CHECK: @printf({{.*}}, double +qnan)
define void @foo6() nounwind {
entry:
	%y = alloca float		; <ptr> [#uses=2]
	%x = alloca float		; <ptr> [#uses=2]
	%"alloca point" = bitcast i32 0 to i32		; <i32> [#uses=0]
	store float +qnan, ptr %x, align 4
	store float 0.000000e+00, ptr %y, align 4
	%0 = load float, ptr %y, align 4		; <float> [#uses=1]
	%1 = fpext float %0 to double		; <double> [#uses=1]
	%2 = load float, ptr %x, align 4		; <float> [#uses=1]
	%3 = fpext float %2 to double		; <double> [#uses=1]
	%4 = frem double %3, %1		; <double> [#uses=1]
	%5 = call i32 (ptr, ...) @printf(ptr @"\01LC", double %4) nounwind		; <i32> [#uses=0]
	br label %return

return:		; preds = %entry
	ret void
}

; CHECK-LABEL: define{{.*}} @foo7(
; CHECK: @printf({{.*}}, double +qnan)
define void @foo7() nounwind {
entry:
	%y = alloca float		; <ptr> [#uses=2]
	%x = alloca float		; <ptr> [#uses=2]
	%"alloca point" = bitcast i32 0 to i32		; <i32> [#uses=0]
	store float +qnan, ptr %x, align 4
	store float 3.500000e+00, ptr %y, align 4
	%0 = load float, ptr %y, align 4		; <float> [#uses=1]
	%1 = fpext float %0 to double		; <double> [#uses=1]
	%2 = load float, ptr %x, align 4		; <float> [#uses=1]
	%3 = fpext float %2 to double		; <double> [#uses=1]
	%4 = frem double %3, %1		; <double> [#uses=1]
	%5 = call i32 (ptr, ...) @printf(ptr @"\01LC", double %4) nounwind		; <i32> [#uses=0]
	br label %return

return:		; preds = %entry
	ret void
}

; CHECK-LABEL: define{{.*}} @foo8(
; CHECK: @printf({{.*}}, double +qnan)
define void @foo8() nounwind {
entry:
	%y = alloca float		; <ptr> [#uses=2]
	%x = alloca float		; <ptr> [#uses=2]
	%"alloca point" = bitcast i32 0 to i32		; <i32> [#uses=0]
	store float +qnan, ptr %x, align 4
	store float +qnan, ptr %y, align 4
	%0 = load float, ptr %y, align 4		; <float> [#uses=1]
	%1 = fpext float %0 to double		; <double> [#uses=1]
	%2 = load float, ptr %x, align 4		; <float> [#uses=1]
	%3 = fpext float %2 to double		; <double> [#uses=1]
	%4 = frem double %3, %1		; <double> [#uses=1]
	%5 = call i32 (ptr, ...) @printf(ptr @"\01LC", double %4) nounwind		; <i32> [#uses=0]
	br label %return

return:		; preds = %entry
	ret void
}

; CHECK-LABEL: define{{.*}} @foo9(
; CHECK: @printf({{.*}}, double +qnan)
define void @foo9() nounwind {
entry:
	%y = alloca float		; <ptr> [#uses=2]
	%x = alloca float		; <ptr> [#uses=2]
	%"alloca point" = bitcast i32 0 to i32		; <i32> [#uses=0]
	store float 0.000000e+00, ptr %x, align 4
	store float +qnan, ptr %y, align 4
	%0 = load float, ptr %y, align 4		; <float> [#uses=1]
	%1 = fpext float %0 to double		; <double> [#uses=1]
	%2 = load float, ptr %x, align 4		; <float> [#uses=1]
	%3 = fpext float %2 to double		; <double> [#uses=1]
	%4 = frem double %3, %1		; <double> [#uses=1]
	%5 = call i32 (ptr, ...) @printf(ptr @"\01LC", double %4) nounwind		; <i32> [#uses=0]
	br label %return

return:		; preds = %entry
	ret void
}

; CHECK-LABEL: define{{.*}} @foo10(
; CHECK: @printf({{.*}}, double 0.000000e+00)
define void @foo10() nounwind {
entry:
	%y = alloca float		; <ptr> [#uses=2]
	%x = alloca float		; <ptr> [#uses=2]
	%"alloca point" = bitcast i32 0 to i32		; <i32> [#uses=0]
	store float 0.000000e+00, ptr %x, align 4
	store float +inf, ptr %y, align 4
	%0 = load float, ptr %y, align 4		; <float> [#uses=1]
	%1 = fpext float %0 to double		; <double> [#uses=1]
	%2 = load float, ptr %x, align 4		; <float> [#uses=1]
	%3 = fpext float %2 to double		; <double> [#uses=1]
	%4 = frem double %3, %1		; <double> [#uses=1]
	%5 = call i32 (ptr, ...) @printf(ptr @"\01LC", double %4) nounwind		; <i32> [#uses=0]
	br label %return

return:		; preds = %entry
	ret void
}

; CHECK-LABEL: define{{.*}} @foo11(
; CHECK: @printf({{.*}}, double +qnan)
define void @foo11() nounwind {
entry:
	%y = alloca float		; <ptr> [#uses=2]
	%x = alloca float		; <ptr> [#uses=2]
	%"alloca point" = bitcast i32 0 to i32		; <i32> [#uses=0]
	store float 0.000000e+00, ptr %x, align 4
	store float 0.000000e+00, ptr %y, align 4
	%0 = load float, ptr %y, align 4		; <float> [#uses=1]
	%1 = fpext float %0 to double		; <double> [#uses=1]
	%2 = load float, ptr %x, align 4		; <float> [#uses=1]
	%3 = fpext float %2 to double		; <double> [#uses=1]
	%4 = frem double %3, %1		; <double> [#uses=1]
	%5 = call i32 (ptr, ...) @printf(ptr @"\01LC", double %4) nounwind		; <i32> [#uses=0]
	br label %return

return:		; preds = %entry
	ret void
}

; CHECK-LABEL: define{{.*}} @foo12(
; CHECK: @printf({{.*}}, double 0.000000e+00)
define void @foo12() nounwind {
entry:
	%y = alloca float		; <ptr> [#uses=2]
	%x = alloca float		; <ptr> [#uses=2]
	%"alloca point" = bitcast i32 0 to i32		; <i32> [#uses=0]
	store float 0.000000e+00, ptr %x, align 4
	store float 3.500000e+00, ptr %y, align 4
	%0 = load float, ptr %y, align 4		; <float> [#uses=1]
	%1 = fpext float %0 to double		; <double> [#uses=1]
	%2 = load float, ptr %x, align 4		; <float> [#uses=1]
	%3 = fpext float %2 to double		; <double> [#uses=1]
	%4 = frem double %3, %1		; <double> [#uses=1]
	%5 = call i32 (ptr, ...) @printf(ptr @"\01LC", double %4) nounwind		; <i32> [#uses=0]
	br label %return

return:		; preds = %entry
	ret void
}

; CHECK-LABEL: define{{.*}} @foo13(
; CHECK: @printf({{.*}}, double +qnan)
define void @foo13() nounwind {
entry:
	%y = alloca float		; <ptr> [#uses=2]
	%x = alloca float		; <ptr> [#uses=2]
	%"alloca point" = bitcast i32 0 to i32		; <i32> [#uses=0]
	store float 3.500000e+00, ptr %x, align 4
	store float +qnan, ptr %y, align 4
	%0 = load float, ptr %y, align 4		; <float> [#uses=1]
	%1 = fpext float %0 to double		; <double> [#uses=1]
	%2 = load float, ptr %x, align 4		; <float> [#uses=1]
	%3 = fpext float %2 to double		; <double> [#uses=1]
	%4 = frem double %3, %1		; <double> [#uses=1]
	%5 = call i32 (ptr, ...) @printf(ptr @"\01LC", double %4) nounwind		; <i32> [#uses=0]
	br label %return

return:		; preds = %entry
	ret void
}

; CHECK-LABEL: define{{.*}} @foo14(
; CHECK: @printf({{.*}}, double 3.500000e+00)
define void @foo14() nounwind {
entry:
	%y = alloca float		; <ptr> [#uses=2]
	%x = alloca float		; <ptr> [#uses=2]
	%"alloca point" = bitcast i32 0 to i32		; <i32> [#uses=0]
	store float 3.500000e+00, ptr %x, align 4
	store float +inf, ptr %y, align 4
	%0 = load float, ptr %y, align 4		; <float> [#uses=1]
	%1 = fpext float %0 to double		; <double> [#uses=1]
	%2 = load float, ptr %x, align 4		; <float> [#uses=1]
	%3 = fpext float %2 to double		; <double> [#uses=1]
	%4 = frem double %3, %1		; <double> [#uses=1]
	%5 = call i32 (ptr, ...) @printf(ptr @"\01LC", double %4) nounwind		; <i32> [#uses=0]
	br label %return

return:		; preds = %entry
	ret void
}

; CHECK-LABEL: define{{.*}} @foo15(
; CHECK: @printf({{.*}}, double +qnan)
define void @foo15() nounwind {
entry:
	%y = alloca float		; <ptr> [#uses=2]
	%x = alloca float		; <ptr> [#uses=2]
	%"alloca point" = bitcast i32 0 to i32		; <i32> [#uses=0]
	store float 3.500000e+00, ptr %x, align 4
	store float 0.000000e+00, ptr %y, align 4
	%0 = load float, ptr %y, align 4		; <float> [#uses=1]
	%1 = fpext float %0 to double		; <double> [#uses=1]
	%2 = load float, ptr %x, align 4		; <float> [#uses=1]
	%3 = fpext float %2 to double		; <double> [#uses=1]
	%4 = frem double %3, %1		; <double> [#uses=1]
	%5 = call i32 (ptr, ...) @printf(ptr @"\01LC", double %4) nounwind		; <i32> [#uses=0]
	br label %return

return:		; preds = %entry
	ret void
}

; CHECK-LABEL: define{{.*}} @foo16(
; CHECK: @printf({{.*}}, double 0.000000e+00)
define void @foo16() nounwind {
entry:
	%y = alloca float		; <ptr> [#uses=2]
	%x = alloca float		; <ptr> [#uses=2]
	%"alloca point" = bitcast i32 0 to i32		; <i32> [#uses=0]
	store float 3.500000e+00, ptr %x, align 4
	store float 3.500000e+00, ptr %y, align 4
	%0 = load float, ptr %y, align 4		; <float> [#uses=1]
	%1 = fpext float %0 to double		; <double> [#uses=1]
	%2 = load float, ptr %x, align 4		; <float> [#uses=1]
	%3 = fpext float %2 to double		; <double> [#uses=1]
	%4 = frem double %3, %1		; <double> [#uses=1]
	%5 = call i32 (ptr, ...) @printf(ptr @"\01LC", double %4) nounwind		; <i32> [#uses=0]
	br label %return

return:		; preds = %entry
	ret void
}
