; RUN: opt < %s -passes=instcombine -S | FileCheck %s

; CHECK-LABEL: define{{.*}} @test(
; CHECK: %X = load volatile i32, ptr %P, align 4
define void @test(ptr %P) {
        ; Dead but not deletable!
        %X = load volatile i32, ptr %P              ; <i32> [#uses=0]
        ret void
}
