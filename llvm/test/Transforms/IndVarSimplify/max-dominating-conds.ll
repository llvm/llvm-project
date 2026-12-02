; RUN: opt -S -passes=indvars < %s | FileCheck %s --check-prefixes=CHECK,DEFAULT
; RUN: opt -S -passes=indvars -scalar-evolution-max-dominating-conds=1 < %s | FileCheck %s --check-prefixes=CHECK,LIMIT

; %c3 is implied by %c1, which is the second dominating condition seen from
; %latch. It is only found if more than one dominating condition is checked.

declare void @use(i1)

define void @second_dominating_cond(i32 %len, i32 %m, i32 %n) {
; CHECK-LABEL: @second_dominating_cond(
; CHECK:       latch:
; DEFAULT-NEXT:  call void @use(i1 true)
; LIMIT-NEXT:    %c3 = icmp ult i32 %iv, %len
; LIMIT-NEXT:    call void @use(i1 %c3)
;
entry:
  br label %loop

loop:
  %iv = phi i32 [ 0, %entry ], [ %iv.next, %latch ]
  %c1 = icmp ult i32 %iv, %len
  br i1 %c1, label %b1, label %fail1

b1:
  %c2 = icmp ult i32 %iv, %m
  br i1 %c2, label %latch, label %fail2

latch:
  %c3 = icmp ult i32 %iv, %len
  call void @use(i1 %c3)
  %iv.next = add nuw nsw i32 %iv, 1
  %cont = icmp slt i32 %iv.next, %n
  br i1 %cont, label %loop, label %exit

fail1:
  ret void

fail2:
  ret void

exit:
  ret void
}
