; RUN: opt < %s -passes=instcombine -S | FileCheck %s
; PR1107
; PR1940

; CHECK-LABEL: define{{.*}} @test(
; CHECK: %c = icmp ugt i8 %A, %B
define i1 @test(i8 %A, i8 %B) {
	%a = zext i8 %A to i32
	%b = zext i8 %B to i32
	%c = icmp sgt i32 %a, %b
	ret i1 %c
}
