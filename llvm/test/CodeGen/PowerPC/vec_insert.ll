; RUN: llc -verify-machineinstrs < %s -mtriple=ppc32-- -mcpu=g5 | FileCheck %s

; CHECK-LABEL: insert:
; CHECK: sth
define <8 x i16> @insert(<8 x i16> %foo, i16 %a) nounwind  {
entry:
	%vecext = insertelement <8 x i16> %foo, i16 %a, i32 7		; <i8> [#uses=1]
	ret <8 x i16> %vecext
}

