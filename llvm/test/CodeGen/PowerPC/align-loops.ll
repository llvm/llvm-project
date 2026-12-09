; RUN: llc -mcpu=a2 -mtriple=powerpc64le-unknown-linux-gnu -align-loops=8 < %s | FileCheck %s -check-prefixes=CHECK,GENERIC-ALIGN8
; RUN: llc -mcpu=pwr9 -mtriple=powerpc64le-unknown-linux-gnu -align-loops=8 < %s | FileCheck %s -check-prefixes=CHECK,PWR-ALIGN8
; RUN: llc -mcpu=a2 -mtriple=powerpc64le-unknown-linux-gnu -align-loops=64 < %s | FileCheck %s -check-prefixes=CHECK,ALIGN64
; RUN: llc -mcpu=pwr9 -mtriple=powerpc64le-unknown-linux-gnu -align-loops=64 < %s | FileCheck %s -check-prefixes=CHECK,ALIGN64

; -align-loops replaces the default loop alignment. The 32-byte alignment of
; small innermost loops still applies on top of it, but does not lower it.

; CHECK-LABEL: general_loop:
; CHECK:            mtctr
; GENERIC-ALIGN8:   .p2align 3
; PWR-ALIGN8:       .p2align 5
; ALIGN64:          .p2align 6
; CHECK:            bdnz
define void @general_loop(ptr %s, i64 %m) {
entry:
  %tobool40 = icmp eq i64 %m, 0
  br i1 %tobool40, label %while.end18, label %while.body3.lr.ph

while.cond.loopexit:                              ; preds = %while.body3
  %tobool = icmp eq i64 %dec, 0
  br i1 %tobool, label %while.end18, label %while.body3.lr.ph

while.body3.lr.ph:                                ; preds = %entry, %while.cond.loopexit
  %m.addr.041 = phi i64 [ %dec, %while.cond.loopexit ], [ %m, %entry ]
  %dec = add nsw i64 %m.addr.041, -1
  %conv = trunc i64 %m.addr.041 to i32
  %conv11 = trunc i64 %dec to i32
  br label %while.body3

while.body3:                                      ; preds = %while.body3.lr.ph, %while.body3
  %n.039 = phi i64 [ %m.addr.041, %while.body3.lr.ph ], [ %dec16, %while.body3 ]
  %inc = add nsw i64 %n.039, 1
  %arrayidx = getelementptr inbounds i32, ptr %s, i64 %n.039
  %inc5 = add nsw i64 %n.039, 2
  %arrayidx6 = getelementptr inbounds i32, ptr %s, i64 %inc
  %sub = sub nsw i64 %dec, %inc5
  %conv7 = trunc i64 %sub to i32
  %arrayidx9 = getelementptr inbounds i32, ptr %s, i64 %inc5
  store i32 %conv7, ptr %arrayidx9, align 4
  store i32 %conv11, ptr %arrayidx6, align 4
  store i32 %conv, ptr %arrayidx, align 4
  %dec16 = add nsw i64 %n.039, -1
  %tobool2 = icmp eq i64 %dec16, 0
  br i1 %tobool2, label %while.cond.loopexit, label %while.body3

while.end18:                                      ; preds = %while.cond.loopexit, %entry
  ret void
}
