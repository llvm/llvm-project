; REQUIRES: asserts
; RUN: llc < %s -stats 2>&1 | FileCheck %s

; CHECK-NOT: instructions sunk

; PR3522

target triple = "i386-pc-linux-gnu"
@.str = external dso_local constant [13 x i8]		; <ptr> [#uses=1]

; CHECK-LABEL: _ada_c34018a:
; CHECK-NOT: instructions sunk
define void @_ada_c34018a() personality ptr @__gxx_personality_v0 {
entry:
	%0 = tail call i32 @report__ident_int(i32 90)		; <i32> [#uses=1]
	%1 = trunc i32 %0 to i8		; <i8> [#uses=1]
	invoke void @__gnat_rcheck_12(ptr @.str, i32 32) noreturn
			to label %invcont unwind label %lpad

invcont:		; preds = %entry
	unreachable

bb22:		; preds = %lpad
	ret void

return:		; preds = %lpad
	ret void

lpad:		; preds = %entry
        %exn = landingpad {ptr, i32}
                 cleanup
	%2 = icmp eq i8 %1, 90		; <i1> [#uses=1]
	br i1 %2, label %return, label %bb22
}

declare void @__gnat_rcheck_12(ptr, i32) noreturn

declare i32 @report__ident_int(i32)

declare i32 @__gxx_personality_v0(...)
