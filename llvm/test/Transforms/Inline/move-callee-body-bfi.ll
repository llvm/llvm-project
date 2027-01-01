; RUN: opt < %s -passes='require<profile-summary>,cgscc(inline)' -S -inline-threshold=50 -inline-cold-callsite-threshold=0 -hot-callsite-threshold=50 | FileCheck %s

; Like bfi-update.ll, but the body of @c is moved into @a. The loop block of @c
; is merged into its rarely executed predecessor. The merged block gets the
; maximum of their frequencies, so the call to @e is not cold and is inlined.

@data = external global i32

define i32 @a(i32 %a1, i1 %a3) !prof !14 {
; CHECK-LABEL: define i32 @a(
; CHECK-NOT: call i32 @c
; CHECK-NOT: call i32 @e
; CHECK: ret
entry:
  %cond = icmp sle i32 %a1, 1
  %a2 = call i32 @c(i32 1, i1 %a3)
  br label %exit
exit:
  ret i32 %a2
}

declare void @ext();

define internal i32 @c(i32 %c1, i1 %c2) {
entry:
  call void @ext()
  br i1 %c2, label %rare, label %exit, !prof !16

rare:
  br label %loop

loop:
  %c11 = call i32 @e(i32 %c1)
  %cond = icmp sle i32 %c1, 1
  br i1 %cond, label %exit, label %loop, !prof !16

exit:
  %c12 = phi i32 [ 0, %entry ], [ %c11, %loop ]
  ret i32 %c12
}

define i32 @e(i32 %c1) !prof !15 {
  call void @ext()
  call void @ext()
  %cond = icmp sle i32 %c1, 1
  br i1 %cond, label %cond_true, label %cond_false

cond_false:
  call void @ext()
  %c2 = load i32, ptr @data, align 4
  %c3 = add i32 %c1, %c2
  %c4 = mul i32 %c3, %c2
  %c5 = add i32 %c4, %c2
  %c6 = mul i32 %c5, %c2
  %c7 = add i32 %c6, %c2
  %c8 = mul i32 %c7, %c2
  %c9 = add i32 %c8, %c2
  %c10 = mul i32 %c9, %c2
  ret i32 %c10

cond_true:
  ret i32 0
}

!llvm.module.flags = !{!0}
!0 = !{i32 1, !"ProfileSummary", !1}
!1 = !{!2, !3, !4, !5, !6, !7, !8, !9}
!2 = !{!"ProfileFormat", !"InstrProf"}
!3 = !{!"TotalCount", i64 10000}
!4 = !{!"MaxCount", i64 1000}
!5 = !{!"MaxInternalCount", i64 1}
!6 = !{!"MaxFunctionCount", i64 1000}
!7 = !{!"NumCounts", i64 3}
!8 = !{!"NumFunctions", i64 3}
!9 = !{!"DetailedSummary", !10}
!10 = !{!11, !12, !13}
!11 = !{i32 10000, i64 1000, i32 1}
!12 = !{i32 999000, i64 1000, i32 1}
!13 = !{i32 999999, i64 5, i32 2}
!14 = !{!"function_entry_count", i64 20}
!15 = !{!"function_entry_count", i64 100}
!16 = !{!"branch_weights", i32 1, i32 9}
