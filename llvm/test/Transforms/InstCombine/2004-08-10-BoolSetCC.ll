; RUN: opt < %s -passes=instcombine -S | FileCheck %s

; CHECK-LABEL: define{{.*}} @test(
; CHECK: ret i1 false
define i1 @test(i1 %V) {
        %Y = icmp ult i1 %V, false              ; <i1> [#uses=1]
        ret i1 %Y
}

