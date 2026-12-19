; RUN: opt -passes=loop-bound-split -verify-each -verify-noalias-scope-decl-dom -S < %s | FileCheck %s

; Only the loop-local scope should be cloned. Its declaration and both
; kinds of memory metadata must agree in each loop.
define void @local_scope(ptr %src, ptr %dst) {
; CHECK-LABEL: define void @local_scope(
; CHECK:       call void @llvm.experimental.noalias.scope.decl(metadata ![[OUTER:[0-9]+]])
; CHECK:       call void @llvm.experimental.noalias.scope.decl(metadata ![[PRE:[0-9]+]])
; CHECK:       load i32, ptr %src, {{.*}}!alias.scope ![[PRE]]
; CHECK:       store i32 {{.*}}, ptr %dst, {{.*}}!alias.scope ![[OUTER]], !noalias ![[PRE]]
; CHECK:       br i1 true,
; CHECK:       call void @llvm.experimental.noalias.scope.decl(metadata ![[POST:[0-9]+]])
; CHECK:       load i32, ptr %src, {{.*}}!alias.scope ![[POST]]
; CHECK:       store i32 {{.*}}, ptr %dst, {{.*}}!alias.scope ![[OUTER]], !noalias ![[POST]]
; CHECK:       br i1 false,
; CHECK:       ![[PRE]] = !{![[PRE_SCOPE:[0-9]+]]}
; CHECK:       ![[PRE_SCOPE]] = distinct !{
; CHECK:       ![[POST]] = !{![[POST_SCOPE:[0-9]+]]}
; CHECK:       ![[POST_SCOPE]] = distinct !{
entry:
  call void @llvm.experimental.noalias.scope.decl(metadata !0)
  br label %loop

loop:
  %i = phi i32 [ 20, %entry ], [ %i.next, %latch ]
  %j = phi i32 [ 0, %entry ], [ %j.next, %latch ]
  call void @llvm.experimental.noalias.scope.decl(metadata !3)
  %x = load i32, ptr %src, !alias.scope !3
  store i32 %x, ptr %dst, !alias.scope !0, !noalias !3
  %cond = icmp ult i32 %j, 40
  br i1 %cond, label %then, label %else

then:
  br label %latch

else:
  br label %latch

latch:
  %i.next = add nsw i32 %i, -1
  %j.next = add nuw nsw i32 %j, 4
  %cont = icmp ne i32 %i.next, 0
  br i1 %cont, label %loop, label %exit

exit:
  ret void
}

!0 = !{!1}
!1 = distinct !{!1, !2, !"outer"}
!2 = distinct !{!2, !"domain"}
!3 = !{!4}
!4 = distinct !{!4, !2, !"inner"}
