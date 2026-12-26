; RUN: opt < %s -passes=instcombine -S | FileCheck %s
; rdar://5278853

; CHECK-LABEL: define{{.*}} @test(
; CHECK: ret i1 true
define i1 @test(i32 %tmp468) {
        %tmp470 = udiv i32 %tmp468, 4           ; <i32> [#uses=2]
        %tmp475 = icmp ult i32 %tmp470, 1073741824              ; <i1> [#uses=1]
        ret i1 %tmp475
}

