; RUN: opt < %s -passes=loop-deletion -S | FileCheck %s
; PR 1564

; CHECK-LABEL: define{{.*}} @out(
; CHECK: switch i32 0, label %unreachable [
define fastcc void @out() {
    start:
            br label %loop
    unreachable:
            unreachable
    loop:
            switch i32 0, label %unreachable [
                     i32 0, label %loop
            ]
}
