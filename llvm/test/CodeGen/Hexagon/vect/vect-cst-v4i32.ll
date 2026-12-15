; RUN: llc -mtriple=hexagon < %s | FileCheck %s
; A splat-constant multiply-add of a v4i32 vector reaches ISel as v2i32
; operations after type legalization. The v2i32 mul-then-add is expanded at
; ISel into two scalar M2_maci, so each lane folds the constant into the
; immediate form Rx += mpyi(Rs,#7) and no combine(#7,#7) is needed.
; CHECK: mpyi(r{{[0-9]+}},#7)
; CHECK-NOT: combine(#7,#7)
@B = common global [400 x i32] zeroinitializer, align 8
@A = common global [400 x i32] zeroinitializer, align 8
@C = common global [400 x i32] zeroinitializer, align 8

define void @run() nounwind {
entry:
  br label %polly.loop_body

polly.loop_after:                                 ; preds = %polly.loop_body
  ret void

polly.loop_body:                                  ; preds = %entry, %polly.loop_body
  %polly.loopiv23 = phi i32 [ 0, %entry ], [ %polly.next_loopiv, %polly.loop_body ]
  %polly.next_loopiv = add nsw i32 %polly.loopiv23, 4
  %p_arrayidx1 = getelementptr [400 x i32], ptr @A, i32 0, i32 %polly.loopiv23
  %p_arrayidx = getelementptr [400 x i32], ptr @B, i32 0, i32 %polly.loopiv23
  %_p_vec_full = load <4 x i32>, ptr %p_arrayidx, align 8
  %mulp_vec = mul <4 x i32> %_p_vec_full, <i32 7, i32 7, i32 7, i32 7>
  %_p_vec_full13 = load <4 x i32>, ptr %p_arrayidx1, align 8
  %addp_vec = add <4 x i32> %_p_vec_full13, %mulp_vec
  store <4 x i32> %addp_vec, ptr %p_arrayidx1, align 8
  %0 = icmp slt i32 %polly.next_loopiv, 400
  br i1 %0, label %polly.loop_body, label %polly.loop_after
}
