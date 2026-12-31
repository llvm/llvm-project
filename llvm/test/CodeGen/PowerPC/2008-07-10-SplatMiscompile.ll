; RUN: llc -verify-machineinstrs < %s -mtriple=ppc32-- -mcpu=g5 | FileCheck %s

; CHECK-LABEL: test:
; CHECK: vadduhm
define <4 x i32> @test() nounwind {
	ret <4 x i32> < i32 4293066722, i32 4293066722, i32 4293066722, i32 4293066722>
}

; CHECK-LABEL: test2:
; CHECK: vsubuhm
define <4 x i32> @test2() nounwind {
	ret <4 x i32> < i32 1114129, i32 1114129, i32 1114129, i32 1114129>
}
