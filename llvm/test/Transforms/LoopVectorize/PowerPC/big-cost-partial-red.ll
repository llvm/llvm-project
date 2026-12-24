; REQUIRES: asserts
; RUN: opt -vectorizer-maximize-bandwidth -mcpu=pwr8 -S -passes=loop-vectorize -disable-output -debug-only=loop-vectorize < %s 2>&1 | FileCheck --check-prefix=P8COST %s
; NOTE: P9 uses 2x 64-bit vector units, P8 and P10 use 1x 128-bit vector unit
; RUN: opt -vectorizer-maximize-bandwidth -mcpu=pwr9 -S -passes=loop-vectorize -disable-output -debug-only=loop-vectorize < %s 2>&1 | FileCheck --check-prefix=P9COST %s
; RUN: opt -vectorizer-maximize-bandwidth -mcpu=pwr10 -S -passes=loop-vectorize -disable-output -debug-only=loop-vectorize < %s 2>&1 | FileCheck --check-prefix=P8COST %s

target datalayout = "e-m:e-Fn32-i64:64-i128:128-n32:64-S128-v256:256:256-v512:512:512"
target triple = "powerpc64le-unknown-linux-gnu"

; Function Attrs: nofree norecurse nosync nounwind memory(argmem: read) uwtable
define i64 @dotu8(ptr noundef readonly captures(none) %a, ptr noundef readonly captures(none) %b, i64 noundef %n) {
; P8COST,P9COST: LV: Checking a loop in 'dotu8'
; P8COST: Cost of 5 for VF 16: EXPRESSION vp<%8> = ir<%sum.08> + partial.reduce.add (mul nuw nsw (ir<%1> zext to i64), (ir<%0> zext to i64))
; P8COST: Cost for VF 16: 9 (Estimated cost per lane: 0.563)
; P9COST: Cost of 10 for VF 16: EXPRESSION vp<%8> = ir<%sum.08> + partial.reduce.add (mul nuw nsw (ir<%1> zext to i64), (ir<%0> zext to i64))
; P9COST: Cost for VF 16: 16 (Estimated cost per lane: 1)
entry:
  %cmp7 = icmp sgt i64 %n, 0
  br i1 %cmp7, label %for.body.preheader, label %for.cond.cleanup

for.body.preheader:                               ; preds = %entry
  br label %for.body

for.cond.cleanup.loopexit:                        ; preds = %for.body
  %add.lcssa = phi i64 [ %add, %for.body ]
  br label %for.cond.cleanup

for.cond.cleanup:                                 ; preds = %for.cond.cleanup.loopexit, %entry
  %sum.0.lcssa = phi i64 [ 0, %entry ], [ %add.lcssa, %for.cond.cleanup.loopexit ]
  ret i64 %sum.0.lcssa

for.body:                                         ; preds = %for.body.preheader, %for.body
  %i.09 = phi i64 [ %inc, %for.body ], [ 0, %for.body.preheader ]
  %sum.08 = phi i64 [ %add, %for.body ], [ 0, %for.body.preheader ]
  %arrayidx = getelementptr inbounds nuw i8, ptr %a, i64 %i.09
  %0 = load i8, ptr %arrayidx, align 1, !tbaa !8
  %conv = zext i8 %0 to i64
  %arrayidx1 = getelementptr inbounds nuw i8, ptr %b, i64 %i.09
  %1 = load i8, ptr %arrayidx1, align 1, !tbaa !8
  %conv2 = zext i8 %1 to i64
  %mul = mul nuw nsw i64 %conv2, %conv
  %add = add nuw nsw i64 %mul, %sum.08
  %inc = add nuw nsw i64 %i.09, 1
  %exitcond.not = icmp eq i64 %inc, %n
  br i1 %exitcond.not, label %for.cond.cleanup.loopexit, label %for.body, !llvm.loop !9
}

; Function Attrs: nofree norecurse nosync nounwind memory(argmem: read) uwtable
define i64 @dots8(ptr noundef readonly captures(none) %a, ptr noundef readonly captures(none) %b, i64 noundef %n) {
; P8COST,P9COST: LV: Checking a loop in 'dots8'
; P8COST: Cost of 8 for VF 16: EXPRESSION vp<%8> = ir<%sum.08> + partial.reduce.add (mul nsw (ir<%1> sext to i64), (ir<%0> sext to i64))
; P8COST: Cost for VF 16: 12 (Estimated cost per lane: 0.75)
; P9COST: Cost of 16 for VF 16: EXPRESSION vp<%8> = ir<%sum.08> + partial.reduce.add (mul nsw (ir<%1> sext to i64), (ir<%0> sext to i64))
; P9COST: Cost for VF 16: 22 (Estimated cost per lane: 1.38)
entry:
  %cmp7 = icmp sgt i64 %n, 0
  br i1 %cmp7, label %for.body, label %for.cond.cleanup

for.cond.cleanup:                                 ; preds = %for.body, %entry
  %sum.0.lcssa = phi i64 [ 0, %entry ], [ %add, %for.body ]
  ret i64 %sum.0.lcssa

for.body:                                         ; preds = %entry, %for.body
  %i.09 = phi i64 [ %inc, %for.body ], [ 0, %entry ]
  %sum.08 = phi i64 [ %add, %for.body ], [ 0, %entry ]
  %arrayidx = getelementptr inbounds nuw i8, ptr %a, i64 %i.09
  %0 = load i8, ptr %arrayidx, align 1, !tbaa !8
  %conv = sext i8 %0 to i64
  %arrayidx1 = getelementptr inbounds nuw i8, ptr %b, i64 %i.09
  %1 = load i8, ptr %arrayidx1, align 1, !tbaa !8
  %conv2 = sext i8 %1 to i64
  %mul = mul nsw i64 %conv2, %conv
  %add = add nsw i64 %mul, %sum.08
  %inc = add nuw nsw i64 %i.09, 1
  %exitcond.not = icmp eq i64 %inc, %n
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body, !llvm.loop !11
}

; Function Attrs: nofree norecurse nosync nounwind memory(argmem: read) uwtable
define i64 @dotus8(ptr nofree noundef readonly captures(none) %a, ptr nofree noundef readonly captures(none) %b, i64 noundef %n) {
; P8COST,P9COST: LV: Checking a loop in 'dotus8'
; P8COST: Cost of 5 for VF 16: EXPRESSION vp<%8> = ir<%sum.08> + partial.reduce.add (mul nsw (ir<%1> sext to i64), (ir<%0> zext to i64))
; P8COST: Cost for VF 16: 9 (Estimated cost per lane: 0.563)
entry:
; P9COST: Cost of 10 for VF 16: EXPRESSION vp<%8> = ir<%sum.08> + partial.reduce.add (mul nsw (ir<%1> sext to i64), (ir<%0> zext to i64))
; P9COST: Cost for VF 16: 16 (Estimated cost per lane: 1)
  %cmp7 = icmp sgt i64 %n, 0
  br i1 %cmp7, label %for.body, label %for.cond.cleanup

for.cond.cleanup:                                 ; preds = %for.body, %entry
  %sum.0.lcssa = phi i64 [ 0, %entry ], [ %add, %for.body ]
  ret i64 %sum.0.lcssa

for.body:                                         ; preds = %entry, %for.body
  %i.09 = phi i64 [ %inc, %for.body ], [ 0, %entry ]
  %sum.08 = phi i64 [ %add, %for.body ], [ 0, %entry ]
  %arrayidx = getelementptr inbounds nuw i8, ptr %a, i64 %i.09
  %0 = load i8, ptr %arrayidx, align 1, !tbaa !8
  %conv = zext i8 %0 to i64
  %arrayidx1 = getelementptr inbounds nuw i8, ptr %b, i64 %i.09
  %1 = load i8, ptr %arrayidx1, align 1, !tbaa !8
  %conv2 = sext i8 %1 to i64
  %mul = mul nsw i64 %conv2, %conv
  %add = add nsw i64 %mul, %sum.08
  %inc = add nuw nsw i64 %i.09, 1
  %exitcond.not = icmp eq i64 %inc, %n
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body, !llvm.loop !13
}

; Function Attrs: nofree norecurse nosync nounwind memory(argmem: read) uwtable
define i64 @dotu16(ptr noundef readonly captures(none) %a, ptr noundef readonly captures(none) %b, i64 noundef %n) {
; P8COST,P9COST: LV: Checking a loop in 'dotu16'
; P8COST: Cost of 5 for VF 8: EXPRESSION vp<%8> = ir<%sum.08> + partial.reduce.add (mul nuw nsw (ir<%1> zext to i64), (ir<%0> zext to i64))
; P8COST: Cost for VF 8: 9 (Estimated cost per lane: 1.13)
; P9COST: Cost of 10 for VF 8: EXPRESSION vp<%8> = ir<%sum.08> + partial.reduce.add (mul nuw nsw (ir<%1> zext to i64), (ir<%0> zext to i64))
; P9COST: Cost for VF 8: 16 (Estimated cost per lane: 2)
entry:
  %cmp7 = icmp sgt i64 %n, 0
  br i1 %cmp7, label %for.body, label %for.cond.cleanup

for.cond.cleanup:                                 ; preds = %for.body, %entry
  %sum.0.lcssa = phi i64 [ 0, %entry ], [ %add, %for.body ]
  ret i64 %sum.0.lcssa

for.body:                                         ; preds = %entry, %for.body
  %i.09 = phi i64 [ %inc, %for.body ], [ 0, %entry ]
  %sum.08 = phi i64 [ %add, %for.body ], [ 0, %entry ]
  %arrayidx = getelementptr inbounds nuw [2 x i8], ptr %a, i64 %i.09
  %0 = load i16, ptr %arrayidx, align 2, !tbaa !12
  %conv = zext i16 %0 to i64
  %arrayidx1 = getelementptr inbounds nuw [2 x i8], ptr %b, i64 %i.09
  %1 = load i16, ptr %arrayidx1, align 2, !tbaa !12
  %conv2 = zext i16 %1 to i64
  %mul = mul nuw nsw i64 %conv2, %conv
  %add = add nuw nsw i64 %mul, %sum.08
  %inc = add nuw nsw i64 %i.09, 1
  %exitcond.not = icmp eq i64 %inc, %n
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body, !llvm.loop !14
}

; Function Attrs: nofree norecurse nosync nounwind memory(argmem: read) uwtable
define i64 @dots16(ptr noundef readonly captures(none) %a, ptr noundef readonly captures(none) %b, i64 noundef %n) {
; P8COST,P9COST: LV: Checking a loop in 'dots16'
; P8COST: Cost of 5 for VF 8: EXPRESSION vp<%8> = ir<%sum.08> + partial.reduce.add (mul nsw (ir<%1> sext to i64), (ir<%0> sext to i64))
; P8COST: Cost for VF 8: 9 (Estimated cost per lane: 1.13)
; P9COST: Cost of 10 for VF 8: EXPRESSION vp<%8> = ir<%sum.08> + partial.reduce.add (mul nsw (ir<%1> sext to i64), (ir<%0> sext to i64))
; P9COST: Cost for VF 8: 16 (Estimated cost per lane: 2)
entry:
  %cmp7 = icmp sgt i64 %n, 0
  br i1 %cmp7, label %for.body, label %for.cond.cleanup

for.cond.cleanup:                                 ; preds = %for.body, %entry
  %sum.0.lcssa = phi i64 [ 0, %entry ], [ %add, %for.body ]
  ret i64 %sum.0.lcssa

for.body:                                         ; preds = %entry, %for.body
  %i.09 = phi i64 [ %inc, %for.body ], [ 0, %entry ]
  %sum.08 = phi i64 [ %add, %for.body ], [ 0, %entry ]
  %arrayidx = getelementptr inbounds nuw [2 x i8], ptr %a, i64 %i.09
  %0 = load i16, ptr %arrayidx, align 2, !tbaa !12
  %conv = sext i16 %0 to i64
  %arrayidx1 = getelementptr inbounds nuw [2 x i8], ptr %b, i64 %i.09
  %1 = load i16, ptr %arrayidx1, align 2, !tbaa !12
  %conv2 = sext i16 %1 to i64
  %mul = mul nsw i64 %conv2, %conv
  %add = add nsw i64 %mul, %sum.08
  %inc = add nuw nsw i64 %i.09, 1
  %exitcond.not = icmp eq i64 %inc, %n
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body, !llvm.loop !15
}

!6 = !{!"omnipotent char", !7, i64 0}
!7 = !{!"Simple C/C++ TBAA"}
!8 = !{!6, !6, i64 0}
!9 = distinct !{!9, !10}
!10 = !{!"llvm.loop.mustprogress"}
!11 = distinct !{!11, !10}
!12 = !{!13, !13, i64 0}
!13 = !{!"short", !6, i64 0}
!14 = distinct !{!14, !10}
!15 = distinct !{!15, !10}
;.
; P8CHECK: [[CHAR_TBAA0]] = !{[[META1:![0-9]+]], [[META1]], i64 0}
; P8CHECK: [[META1]] = !{!"omnipotent char", [[META2:![0-9]+]], i64 0}
; P8CHECK: [[META2]] = !{!"Simple C/C++ TBAA"}
; P8CHECK: [[LOOP3]] = distinct !{[[LOOP3]], [[META4:![0-9]+]], [[META5:![0-9]+]], [[META6:![0-9]+]]}
; P8CHECK: [[META4]] = !{!"llvm.loop.mustprogress"}
; P8CHECK: [[META5]] = !{!"llvm.loop.isvectorized", i32 1}
; P8CHECK: [[META6]] = !{!"llvm.loop.unroll.runtime.disable"}
; P8CHECK: [[PROF7]] = !{!"branch_weights", i32 16, i32 112}
; P8CHECK: [[LOOP8]] = distinct !{[[LOOP8]], [[META4]], [[META5]], [[META6]]}
; P8CHECK: [[LOOP9]] = distinct !{[[LOOP9]], [[META4]], [[META6]], [[META5]]}
; P8CHECK: [[LOOP10]] = distinct !{[[LOOP10]], [[META4]], [[META5]], [[META6]]}
; P8CHECK: [[LOOP11]] = distinct !{[[LOOP11]], [[META4]], [[META5]], [[META6]]}
; P8CHECK: [[LOOP12]] = distinct !{[[LOOP12]], [[META4]], [[META6]], [[META5]]}
; P8CHECK: [[LOOP13]] = distinct !{[[LOOP13]], [[META5]], [[META6]]}
; P8CHECK: [[LOOP14]] = distinct !{[[LOOP14]], [[META5]], [[META6]]}
; P8CHECK: [[LOOP15]] = distinct !{[[LOOP15]], [[META6]], [[META5]]}
; P8CHECK: [[SHORT_TBAA16]] = !{[[META17:![0-9]+]], [[META17]], i64 0}
; P8CHECK: [[META17]] = !{!"short", [[META1]], i64 0}
; P8CHECK: [[LOOP18]] = distinct !{[[LOOP18]], [[META4]], [[META5]], [[META6]]}
; P8CHECK: [[PROF19]] = !{!"branch_weights", i32 8, i32 56}
; P8CHECK: [[LOOP20]] = distinct !{[[LOOP20]], [[META4]], [[META5]], [[META6]]}
; P8CHECK: [[LOOP21]] = distinct !{[[LOOP21]], [[META4]], [[META6]], [[META5]]}
; P8CHECK: [[LOOP22]] = distinct !{[[LOOP22]], [[META4]], [[META5]], [[META6]]}
; P8CHECK: [[LOOP23]] = distinct !{[[LOOP23]], [[META4]], [[META5]], [[META6]]}
; P8CHECK: [[LOOP24]] = distinct !{[[LOOP24]], [[META4]], [[META6]], [[META5]]}
;.
; P9CHECK: [[CHAR_TBAA0]] = !{[[META1:![0-9]+]], [[META1]], i64 0}
; P9CHECK: [[META1]] = !{!"omnipotent char", [[META2:![0-9]+]], i64 0}
; P9CHECK: [[META2]] = !{!"Simple C/C++ TBAA"}
; P9CHECK: [[LOOP3]] = distinct !{[[LOOP3]], [[META4:![0-9]+]], [[META5:![0-9]+]], [[META6:![0-9]+]]}
; P9CHECK: [[META4]] = !{!"llvm.loop.mustprogress"}
; P9CHECK: [[META5]] = !{!"llvm.loop.isvectorized", i32 1}
; P9CHECK: [[META6]] = !{!"llvm.loop.unroll.runtime.disable"}
; P9CHECK: [[PROF7]] = !{!"branch_weights", i32 16, i32 112}
; P9CHECK: [[LOOP8]] = distinct !{[[LOOP8]], [[META4]], [[META5]], [[META6]]}
; P9CHECK: [[LOOP9]] = distinct !{[[LOOP9]], [[META4]], [[META6]], [[META5]]}
; P9CHECK: [[LOOP10]] = distinct !{[[LOOP10]], [[META4]], [[META5]], [[META6]]}
; P9CHECK: [[LOOP11]] = distinct !{[[LOOP11]], [[META4]], [[META5]], [[META6]]}
; P9CHECK: [[LOOP12]] = distinct !{[[LOOP12]], [[META4]], [[META6]], [[META5]]}
; P9CHECK: [[LOOP13]] = distinct !{[[LOOP13]], [[META5]], [[META6]]}
; P9CHECK: [[LOOP14]] = distinct !{[[LOOP14]], [[META5]], [[META6]]}
; P9CHECK: [[LOOP15]] = distinct !{[[LOOP15]], [[META6]], [[META5]]}
; P9CHECK: [[SHORT_TBAA16]] = !{[[META17:![0-9]+]], [[META17]], i64 0}
; P9CHECK: [[META17]] = !{!"short", [[META1]], i64 0}
; P9CHECK: [[LOOP18]] = distinct !{[[LOOP18]], [[META4]], [[META5]], [[META6]]}
; P9CHECK: [[PROF19]] = !{!"branch_weights", i32 8, i32 56}
; P9CHECK: [[LOOP20]] = distinct !{[[LOOP20]], [[META4]], [[META5]], [[META6]]}
; P9CHECK: [[LOOP21]] = distinct !{[[LOOP21]], [[META4]], [[META6]], [[META5]]}
; P9CHECK: [[LOOP22]] = distinct !{[[LOOP22]], [[META4]], [[META5]], [[META6]]}
; P9CHECK: [[LOOP23]] = distinct !{[[LOOP23]], [[META4]], [[META5]], [[META6]]}
; P9CHECK: [[LOOP24]] = distinct !{[[LOOP24]], [[META4]], [[META6]], [[META5]]}
;.
; P10CHECK: [[CHAR_TBAA0]] = !{[[META1:![0-9]+]], [[META1]], i64 0}
; P10CHECK: [[META1]] = !{!"omnipotent char", [[META2:![0-9]+]], i64 0}
; P10CHECK: [[META2]] = !{!"Simple C/C++ TBAA"}
; P10CHECK: [[LOOP3]] = distinct !{[[LOOP3]], [[META4:![0-9]+]], [[META5:![0-9]+]], [[META6:![0-9]+]]}
; P10CHECK: [[META4]] = !{!"llvm.loop.mustprogress"}
; P10CHECK: [[META5]] = !{!"llvm.loop.isvectorized", i32 1}
; P10CHECK: [[META6]] = !{!"llvm.loop.unroll.runtime.disable"}
; P10CHECK: [[PROF7]] = !{!"branch_weights", i32 16, i32 112}
; P10CHECK: [[LOOP8]] = distinct !{[[LOOP8]], [[META4]], [[META5]], [[META6]]}
; P10CHECK: [[LOOP9]] = distinct !{[[LOOP9]], [[META4]], [[META6]], [[META5]]}
; P10CHECK: [[LOOP10]] = distinct !{[[LOOP10]], [[META4]], [[META5]], [[META6]]}
; P10CHECK: [[LOOP11]] = distinct !{[[LOOP11]], [[META4]], [[META5]], [[META6]]}
; P10CHECK: [[LOOP12]] = distinct !{[[LOOP12]], [[META4]], [[META6]], [[META5]]}
; P10CHECK: [[LOOP13]] = distinct !{[[LOOP13]], [[META5]], [[META6]]}
; P10CHECK: [[LOOP14]] = distinct !{[[LOOP14]], [[META5]], [[META6]]}
; P10CHECK: [[LOOP15]] = distinct !{[[LOOP15]], [[META6]], [[META5]]}
; P10CHECK: [[SHORT_TBAA16]] = !{[[META17:![0-9]+]], [[META17]], i64 0}
; P10CHECK: [[META17]] = !{!"short", [[META1]], i64 0}
; P10CHECK: [[LOOP18]] = distinct !{[[LOOP18]], [[META4]], [[META5]], [[META6]]}
; P10CHECK: [[PROF19]] = !{!"branch_weights", i32 8, i32 56}
; P10CHECK: [[LOOP20]] = distinct !{[[LOOP20]], [[META4]], [[META5]], [[META6]]}
; P10CHECK: [[LOOP21]] = distinct !{[[LOOP21]], [[META4]], [[META6]], [[META5]]}
; P10CHECK: [[LOOP22]] = distinct !{[[LOOP22]], [[META4]], [[META5]], [[META6]]}
; P10CHECK: [[LOOP23]] = distinct !{[[LOOP23]], [[META4]], [[META5]], [[META6]]}
; P10CHECK: [[LOOP24]] = distinct !{[[LOOP24]], [[META4]], [[META6]], [[META5]]}
;.
