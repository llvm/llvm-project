; RUN: opt < %s -passes=instcombine -S | FileCheck %s

; CHECK-LABEL: define{{.*}} @test(
; CHECK: store volatile <4 x float> zeroinitializer, ptr %votf, align 16
define void @test() {
	%votf = alloca <4 x float>		; <ptr> [#uses=1]
	store volatile <4 x float> zeroinitializer, ptr %votf, align 16
	ret void
}

