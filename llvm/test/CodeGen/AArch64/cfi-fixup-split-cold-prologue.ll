; RUN: llc -mtriple=aarch64-linux-gnu -function-splitting=all < %s | FileCheck %s

; With machine function splitting, the shrink-wrapped prologue can move to the
; cold part (%slow) while the loop that calls @h stays hot. The loop is laid
; out before the prologue and runs with the frame, so it needs a copy of the
; prologue CFI.

; CHECK-LABEL: cold_prologue:
; CHECK:         // %loop
; CHECK-NEXT:    // =>This Inner Loop Header: Depth=1
; CHECK-NEXT:    .cfi_def_cfa_offset 48
; CHECK-NEXT:    .cfi_def_cfa w29, 48
; CHECK-NEXT:    .cfi_offset w19, -8
; CHECK-NEXT:    .cfi_offset w20, -16
; CHECK-NEXT:    .cfi_offset w21, -32
; CHECK-NEXT:    .cfi_offset w30, -40
; CHECK-NEXT:    .cfi_offset w29, -48
; CHECK:         bl h
; CHECK:       cold_prologue.cold:
; CHECK:         stp x29, x30, [sp, #-48]!

declare i32 @g(i32)
declare void @h(i32)

define i32 @cold_prologue(i32 %x, i32 %n) uwtable "frame-pointer"="non-leaf" !prof !0 {
entry:
  %c = icmp eq i32 %x, 7
  br i1 %c, label %slow, label %fast, !prof !1
fast:
  ret i32 0
slow:
  %v = call i32 @g(i32 %x)
  br label %loop
loop:
  %i = phi i32 [ 0, %slow ], [ %i.next, %loop ]
  call void @h(i32 %i)
  %i.next = add i32 %i, 1
  %d = icmp eq i32 %i.next, %n
  br i1 %d, label %exit, label %loop, !prof !2
exit:
  ret i32 %v
}

!llvm.module.flags = !{!3}

!0 = !{!"function_entry_count", i64 1000}
!1 = !{!"branch_weights", i32 1, i32 1000}
!2 = !{!"branch_weights", i32 1, i32 100000}
!3 = !{i32 1, !"ProfileSummary", !4}
!4 = !{!5, !6, !7, !8, !9, !10, !11, !12}
!5 = !{!"ProfileFormat", !"InstrProf"}
!6 = !{!"TotalCount", i64 1000000}
!7 = !{!"MaxCount", i64 990000}
!8 = !{!"MaxInternalCount", i64 990000}
!9 = !{!"MaxFunctionCount", i64 10000}
!10 = !{!"NumCounts", i64 4}
!11 = !{!"NumFunctions", i64 4}
!12 = !{!"DetailedSummary", !13}
!13 = !{!14, !15, !16}
!14 = !{i32 10000, i64 100, i32 1}
!15 = !{i32 999900, i64 100, i32 1}
!16 = !{i32 999999, i64 1, i32 2}
