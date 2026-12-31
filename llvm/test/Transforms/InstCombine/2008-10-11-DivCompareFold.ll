; RUN: opt < %s -passes=instcombine -S | FileCheck %s
; PR2697

; CHECK-LABEL: define{{.*}} @x(
; CHECK: ret i1 false
define i1 @x(i32 %x) nounwind {
	%div = sdiv i32 %x, 65536		; <i32> [#uses=1]
	%cmp = icmp slt i32 %div, -65536
	ret i1 %cmp
}
