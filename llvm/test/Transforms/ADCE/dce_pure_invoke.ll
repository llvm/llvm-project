; RUN: opt < %s -passes=adce -S | FileCheck %s

declare i32 @strlen(ptr) readnone

; CHECK-LABEL: define{{.*}} @test(
; CHECK: %1 = invoke i32 @strlen(ptr null)
define i32 @test() personality ptr @__gxx_personality_v0 {
	; invoke of pure function should not be deleted!
	invoke i32 @strlen( ptr null ) readnone
			to label %Cont unwind label %Other		; <i32>:1 [#uses=0]

Cont:		; preds = %0
	ret i32 0

Other:		; preds = %0
         %exn = landingpad {ptr, i32}
                  cleanup
	ret i32 1
}

declare i32 @__gxx_personality_v0(...)
