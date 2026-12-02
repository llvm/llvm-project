; RUN: llc -mtriple=hexagon -mcpu=hexagonv68 -mattr=+hmx -filetype=obj \
; RUN:   -verify-machineinstrs < %s -o /dev/null
; RUN: llc -O0 -mtriple=hexagon -mcpu=hexagonv68 -mattr=+hmx -filetype=obj \
; RUN:   -verify-machineinstrs < %s -o /dev/null
; RUN: llc -mtriple=hexagon -mcpu=hexagonv68 -mattr=+hmx \
; RUN:   -stop-after=hexagon-merge-activate-weight < %s | FileCheck %s

; Eight activation/weight pairs in a loop with more live values than
; registers. A weight operand is spilled and reloaded right before the weight
; instruction. If the reload reuses a register killed by the activation, the
; pair cannot be put back together after register allocation, and the object
; emission fails with "packet has HMX activation without a weight". The
; registers read by the activation are kept live until the weight by adding
; them to the weight as implicit uses.

; CHECK-LABEL: name: f
; CHECK: M8_mxmem_sm_act_hf [[A1:%[0-9]+]], [[A2:%[0-9]+]]
; CHECK-NEXT: M8_mxmemdp_wei_hf %{{[0-9]+}}, %{{[0-9]+}}, implicit [[A1]], implicit [[A2]]

define void @f(ptr %m, i32 %iters) {
entry:
  %cmp = icmp sgt i32 %iters, 0
  br i1 %cmp, label %for.body5.lr.ph, label %for.cond.cleanup4

for.body5.lr.ph:
  %p0 = getelementptr inbounds i8, ptr %m, i32 0
  %m.sroa.0.0.copyload = load i32, ptr %p0, align 4
  %p6 = getelementptr inbounds i8, ptr %m, i32 24
  %m.sroa.6.0.copyload = load i32, ptr %p6, align 4
  %p9 = getelementptr inbounds i8, ptr %m, i32 36
  %m.sroa.9.0.copyload = load i32, ptr %p9, align 4
  %p10 = getelementptr inbounds i8, ptr %m, i32 40
  %m.sroa.10.0.copyload = load i32, ptr %p10, align 4
  %p11 = getelementptr inbounds i8, ptr %m, i32 44
  %m.sroa.11.0.copyload = load i32, ptr %p11, align 4
  %p14 = getelementptr inbounds i8, ptr %m, i32 56
  %m.sroa.14.0.copyload = load i32, ptr %p14, align 4
  %p17 = getelementptr inbounds i8, ptr %m, i32 68
  %m.sroa.17.0.copyload = load i32, ptr %p17, align 4
  %p18 = getelementptr inbounds i8, ptr %m, i32 72
  %m.sroa.18.0.copyload = load i32, ptr %p18, align 4
  %p19 = getelementptr inbounds i8, ptr %m, i32 76
  %m.sroa.19.0.copyload = load i32, ptr %p19, align 4
  %p22 = getelementptr inbounds i8, ptr %m, i32 88
  %m.sroa.22.0.copyload = load i32, ptr %p22, align 4
  %p25 = getelementptr inbounds i8, ptr %m, i32 100
  %m.sroa.25.0.copyload = load i32, ptr %p25, align 4
  %p26 = getelementptr inbounds i8, ptr %m, i32 104
  %m.sroa.26.0.copyload = load i32, ptr %p26, align 4
  %p27 = getelementptr inbounds i8, ptr %m, i32 108
  %m.sroa.27.0.copyload = load i32, ptr %p27, align 4
  %p30 = getelementptr inbounds i8, ptr %m, i32 120
  %m.sroa.30.0.copyload = load i32, ptr %p30, align 4
  %p33 = getelementptr inbounds i8, ptr %m, i32 132
  %m.sroa.33.0.copyload = load i32, ptr %p33, align 4
  %p34 = getelementptr inbounds i8, ptr %m, i32 136
  %m.sroa.34.0.copyload = load i32, ptr %p34, align 4
  %p35 = getelementptr inbounds i8, ptr %m, i32 140
  %m.sroa.35.0.copyload = load i32, ptr %p35, align 4
  %p38 = getelementptr inbounds i8, ptr %m, i32 152
  %m.sroa.38.0.copyload = load i32, ptr %p38, align 4
  %p41 = getelementptr inbounds i8, ptr %m, i32 164
  %m.sroa.41.0.copyload = load i32, ptr %p41, align 4
  %p42 = getelementptr inbounds i8, ptr %m, i32 168
  %m.sroa.42.0.copyload = load i32, ptr %p42, align 4
  %p43 = getelementptr inbounds i8, ptr %m, i32 172
  %m.sroa.43.0.copyload = load i32, ptr %p43, align 4
  %p46 = getelementptr inbounds i8, ptr %m, i32 184
  %m.sroa.46.0.copyload = load i32, ptr %p46, align 4
  %p49 = getelementptr inbounds i8, ptr %m, i32 196
  %m.sroa.49.0.copyload = load i32, ptr %p49, align 4
  %p50 = getelementptr inbounds i8, ptr %m, i32 200
  %m.sroa.50.0.copyload = load i32, ptr %p50, align 4
  %p51 = getelementptr inbounds i8, ptr %m, i32 204
  %m.sroa.51.0.copyload = load i32, ptr %p51, align 4
  %p54 = getelementptr inbounds i8, ptr %m, i32 216
  %m.sroa.54.0.copyload = load i32, ptr %p54, align 4
  %p57 = getelementptr inbounds i8, ptr %m, i32 228
  %m.sroa.57.0.copyload = load i32, ptr %p57, align 4
  %p58 = getelementptr inbounds i8, ptr %m, i32 232
  %m.sroa.58.0.copyload = load i32, ptr %p58, align 4
  %p59 = getelementptr inbounds i8, ptr %m, i32 236
  %m.sroa.59.0.copyload = load i32, ptr %p59, align 4
  %p62 = getelementptr inbounds i8, ptr %m, i32 248
  %m.sroa.62.0.copyload = load i32, ptr %p62, align 4
  %p65 = getelementptr inbounds i8, ptr %m, i32 260
  %m.sroa.65.0.copyload = load i32, ptr %p65, align 4
  %p66 = getelementptr inbounds i8, ptr %m, i32 264
  %m.sroa.66.0.copyload = load i32, ptr %p66, align 4
  br label %for.body5

for.body5:                                        ; preds = %for.body5.lr.ph, %for.body5
  %m.sroa.62.0 = phi i32 [ %m.sroa.62.0.copyload, %for.body5.lr.ph ], [ %add21.7, %for.body5 ]
  %m.sroa.59.0 = phi i32 [ %m.sroa.59.0.copyload, %for.body5.lr.ph ], [ %add.7, %for.body5 ]
  %m.sroa.54.0 = phi i32 [ %m.sroa.54.0.copyload, %for.body5.lr.ph ], [ %add21.6, %for.body5 ]
  %m.sroa.51.0 = phi i32 [ %m.sroa.51.0.copyload, %for.body5.lr.ph ], [ %add.6, %for.body5 ]
  %m.sroa.46.0 = phi i32 [ %m.sroa.46.0.copyload, %for.body5.lr.ph ], [ %add21.5, %for.body5 ]
  %m.sroa.43.0 = phi i32 [ %m.sroa.43.0.copyload, %for.body5.lr.ph ], [ %add.5, %for.body5 ]
  %m.sroa.38.0 = phi i32 [ %m.sroa.38.0.copyload, %for.body5.lr.ph ], [ %add21.4, %for.body5 ]
  %m.sroa.35.0 = phi i32 [ %m.sroa.35.0.copyload, %for.body5.lr.ph ], [ %add.4, %for.body5 ]
  %m.sroa.30.0 = phi i32 [ %m.sroa.30.0.copyload, %for.body5.lr.ph ], [ %add21.3, %for.body5 ]
  %m.sroa.27.0 = phi i32 [ %m.sroa.27.0.copyload, %for.body5.lr.ph ], [ %add.3, %for.body5 ]
  %m.sroa.22.0 = phi i32 [ %m.sroa.22.0.copyload, %for.body5.lr.ph ], [ %add21.2, %for.body5 ]
  %m.sroa.19.0 = phi i32 [ %m.sroa.19.0.copyload, %for.body5.lr.ph ], [ %add.2, %for.body5 ]
  %m.sroa.14.0 = phi i32 [ %m.sroa.14.0.copyload, %for.body5.lr.ph ], [ %add21.1, %for.body5 ]
  %m.sroa.11.0 = phi i32 [ %m.sroa.11.0.copyload, %for.body5.lr.ph ], [ %add.1, %for.body5 ]
  %m.sroa.6.0 = phi i32 [ %m.sroa.6.0.copyload, %for.body5.lr.ph ], [ %add21, %for.body5 ]
  %m.sroa.0.0 = phi i32 [ %m.sroa.0.0.copyload, %for.body5.lr.ph ], [ %add, %for.body5 ]
  %it.067 = phi i32 [ 0, %for.body5.lr.ph ], [ %inc26, %for.body5 ]
  tail call void @llvm.hexagon.M8.mxmem.sm.act.hf(i32 %m.sroa.0.0, i32 %m.sroa.9.0.copyload)
  tail call void @llvm.hexagon.M8.mxmemdp.wei.hf(i32 %m.sroa.6.0, i32 %m.sroa.10.0.copyload)
  tail call void @llvm.hexagon.M8.mxmem.sm.act.hf(i32 %m.sroa.11.0, i32 %m.sroa.17.0.copyload)
  tail call void @llvm.hexagon.M8.mxmemdp.wei.hf(i32 %m.sroa.14.0, i32 %m.sroa.18.0.copyload)
  tail call void @llvm.hexagon.M8.mxmem.sm.act.hf(i32 %m.sroa.19.0, i32 %m.sroa.25.0.copyload)
  tail call void @llvm.hexagon.M8.mxmemdp.wei.hf(i32 %m.sroa.22.0, i32 %m.sroa.26.0.copyload)
  tail call void @llvm.hexagon.M8.mxmem.sm.act.hf(i32 %m.sroa.27.0, i32 %m.sroa.33.0.copyload)
  tail call void @llvm.hexagon.M8.mxmemdp.wei.hf(i32 %m.sroa.30.0, i32 %m.sroa.34.0.copyload)
  tail call void @llvm.hexagon.M8.mxmem.sm.act.hf(i32 %m.sroa.35.0, i32 %m.sroa.41.0.copyload)
  tail call void @llvm.hexagon.M8.mxmemdp.wei.hf(i32 %m.sroa.38.0, i32 %m.sroa.42.0.copyload)
  tail call void @llvm.hexagon.M8.mxmem.sm.act.hf(i32 %m.sroa.43.0, i32 %m.sroa.49.0.copyload)
  tail call void @llvm.hexagon.M8.mxmemdp.wei.hf(i32 %m.sroa.46.0, i32 %m.sroa.50.0.copyload)
  tail call void @llvm.hexagon.M8.mxmem.sm.act.hf(i32 %m.sroa.51.0, i32 %m.sroa.57.0.copyload)
  tail call void @llvm.hexagon.M8.mxmemdp.wei.hf(i32 %m.sroa.54.0, i32 %m.sroa.58.0.copyload)
  tail call void @llvm.hexagon.M8.mxmem.sm.act.hf(i32 %m.sroa.59.0, i32 %m.sroa.65.0.copyload)
  tail call void @llvm.hexagon.M8.mxmemdp.wei.hf(i32 %m.sroa.62.0, i32 %m.sroa.66.0.copyload)
  %add = add i32 %m.sroa.0.0, 2048
  %add21 = add i32 %m.sroa.6.0, 2048
  %add.1 = add i32 %m.sroa.11.0, 2048
  %add21.1 = add i32 %m.sroa.14.0, 2048
  %add.2 = add i32 %m.sroa.19.0, 2048
  %add21.2 = add i32 %m.sroa.22.0, 2048
  %add.3 = add i32 %m.sroa.27.0, 2048
  %add21.3 = add i32 %m.sroa.30.0, 2048
  %add.4 = add i32 %m.sroa.35.0, 2048
  %add21.4 = add i32 %m.sroa.38.0, 2048
  %add.5 = add i32 %m.sroa.43.0, 2048
  %add21.5 = add i32 %m.sroa.46.0, 2048
  %add.6 = add i32 %m.sroa.51.0, 2048
  %add21.6 = add i32 %m.sroa.54.0, 2048
  %add.7 = add i32 %m.sroa.59.0, 2048
  %add21.7 = add i32 %m.sroa.62.0, 2048
  %inc26 = add nuw nsw i32 %it.067, 1
  %exitcond.not = icmp eq i32 %inc26, %iters
  br i1 %exitcond.not, label %for.cond.cleanup4, label %for.body5, !llvm.loop !8

for.cond.cleanup4:
  ret void
}

declare void @llvm.hexagon.M8.mxmem.sm.act.hf(i32, i32)
declare void @llvm.hexagon.M8.mxmemdp.wei.hf(i32, i32)

!8 = distinct !{!8, !9}
!9 = !{!"llvm.loop.mustprogress"}
