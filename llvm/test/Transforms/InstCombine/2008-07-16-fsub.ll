; RUN: opt < %s -passes=instcombine -S | FileCheck %s
; PR2553

; CHECK-LABEL: define{{.*}} @test(
; CHECK: %Y = fsub double %X, %X
define double @test(double %X) nounwind {
	; fsub of self can't be optimized away.
	%Y = fsub double %X, %X
	ret double %Y
}
