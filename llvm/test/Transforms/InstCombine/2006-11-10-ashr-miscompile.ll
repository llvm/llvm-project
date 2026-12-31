; RUN: opt < %s -passes=instcombine -S | FileCheck %s
; Verify this is not turned into -1.

; CHECK-LABEL: define{{.*}} @test(
; CHECK: %B = lshr i32 -1, %shift.upgrd.1
define i32 @test(i8 %amt) {
        %shift.upgrd.1 = zext i8 %amt to i32            ; <i32> [#uses=1]
        %B = lshr i32 -1, %shift.upgrd.1                ; <i32> [#uses=1]
        ret i32 %B
}

