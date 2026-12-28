; RUN: llc -mtriple=hexagon -O2 -stop-after=hexagon-split-double < %s | FileCheck %s

; The profit of splitting a register partition is weighted by loop depth.
; Savings outside of a loop must not pay for the REG_SEQUENCE and COPY
; instructions that splitting adds inside of it.

; The accumulator is fed and consumed by a fixed instruction (vrmpybu) in the
; loop. Its only splittable uses are after the loop, so splitting it would
; rebuild the register pair on every iteration. Keep it as a pair.
; CHECK-LABEL: name: accum_fixed
; CHECK: bb.{{[0-9]+}}.loop:
; CHECK: %[[ACC:[0-9]+]]:doubleregs = PHI
; CHECK-NOT: REG_SEQUENCE
; CHECK: M5_vrmacbuu %[[ACC]]
; CHECK-NOT: REG_SEQUENCE
; CHECK: bb.{{[0-9]+}}.exit:
define i32 @accum_fixed(ptr %a, ptr %b, i32 %n) {
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %loop, label %exit

loop:
  %acc = phi i64 [ 0, %entry ], [ %acc.next, %loop ]
  %pa = phi ptr [ %a, %entry ], [ %pa.next, %loop ]
  %pb = phi ptr [ %b, %entry ], [ %pb.next, %loop ]
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %va = load i64, ptr %pa, align 8
  %vb = load i64, ptr %pb, align 8
  %acc.next = call i64 @llvm.hexagon.M5.vrmacbuu(i64 %acc, i64 %va, i64 %vb)
  %pa.next = getelementptr i8, ptr %pa, i32 8
  %pb.next = getelementptr i8, ptr %pb, i32 8
  %i.next = add nsw i32 %i, 1
  %done = icmp eq i32 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  %r = phi i64 [ 0, %entry ], [ %acc.next, %loop ]
  %lo = trunc i64 %r to i32
  %hi64 = lshr i64 %r, 32
  %hi = trunc i64 %hi64 to i32
  %sum = add i32 %lo, %hi
  ret i32 %sum
}

; The loop-carried value is updated by a splittable instruction (and with a
; mask whose halves are 0 and -1), so splitting still pays off in the loop.
; CHECK-LABEL: name: accum_splittable
; CHECK: bb.{{[0-9]+}}.loop:
; CHECK-NOT: A2_andp
; CHECK: = A2_and %
; CHECK: bb.{{[0-9]+}}.exit:
define i32 @accum_splittable(ptr %a, i32 %n) {
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %loop, label %exit

loop:
  %acc = phi i64 [ 0, %entry ], [ %acc.next, %loop ]
  %pa = phi ptr [ %a, %entry ], [ %pa.next, %loop ]
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %va = load i64, ptr %pa, align 8
  %x = xor i64 %acc, %va
  %acc.next = and i64 %x, -4294967296
  %pa.next = getelementptr i8, ptr %pa, i32 8
  %i.next = add nsw i32 %i, 1
  %done = icmp eq i32 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  %r = phi i64 [ 0, %entry ], [ %acc.next, %loop ]
  %lo = trunc i64 %r to i32
  %hi64 = lshr i64 %r, 32
  %hi = trunc i64 %hi64 to i32
  %sum = add i32 %lo, %hi
  ret i32 %sum
}

declare i64 @llvm.hexagon.M5.vrmacbuu(i64, i64, i64)
