; RUN: opt -p loop-vectorize -force-vector-width=4 -force-vector-interleave=1 -S %s | FileCheck %s

declare float @llvm.arithmetic.fence.f32(float)
declare double @llvm.arithmetic.fence.f64(double)

define void @fptrunc_with_arithmetic_fence(ptr noalias readonly %src, ptr noalias writeonly %dst, i64 %n) {
; CHECK-LABEL: define void @fptrunc_with_arithmetic_fence(
; CHECK:       vector.body:
; CHECK:         [[LOAD:%.*]] = load <4 x double>, ptr {{.*}}, align 8
; CHECK-NEXT:    [[TRUNC:%.*]] = fptrunc <4 x double> [[LOAD]] to <4 x float>
; CHECK-NEXT:    [[FENCE:%.*]] = call <4 x float> @llvm.arithmetic.fence.v4f32(<4 x float> [[TRUNC]])
; CHECK-NEXT:    [[DST_GEP:%.*]] = getelementptr inbounds float, ptr %dst, i64 {{%.*}}
; CHECK-NEXT:    store <4 x float> [[FENCE]], ptr [[DST_GEP]], align 4
;
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %gep.src = getelementptr inbounds double, ptr %src, i64 %iv
  %v = load double, ptr %gep.src, align 8
  %t = fptrunc double %v to float
  %f = call float @llvm.arithmetic.fence.f32(float %t)
  %gep.dst = getelementptr inbounds float, ptr %dst, i64 %iv
  store float %f, ptr %gep.dst, align 4
  %iv.next = add nuw nsw i64 %iv, 1
  %ec = icmp eq i64 %iv.next, %n
  br i1 %ec, label %exit, label %loop

exit:
  ret void
}

define void @contract_fmul_fence_fadd(ptr noalias readonly %a, ptr noalias readonly %b, ptr noalias readonly %c, ptr noalias writeonly %dst, i64 %n) {
; CHECK-LABEL: define void @contract_fmul_fence_fadd(
; CHECK:       vector.body:
; CHECK:         [[MUL:%.*]] = fmul contract <4 x double> {{%.*}}, {{%.*}}
; CHECK-NEXT:    [[FENCE:%.*]] = call <4 x double> @llvm.arithmetic.fence.v4f64(<4 x double> [[MUL]])
; CHECK-NEXT:    [[ADD:%.*]] = fadd contract <4 x double> [[FENCE]], {{%.*}}
; CHECK-NEXT:    [[DST_GEP:%.*]] = getelementptr inbounds double, ptr %dst, i64 {{%.*}}
; CHECK-NEXT:    store <4 x double> [[ADD]], ptr [[DST_GEP]], align 8
;
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %ga = getelementptr inbounds double, ptr %a, i64 %iv
  %gb = getelementptr inbounds double, ptr %b, i64 %iv
  %gc = getelementptr inbounds double, ptr %c, i64 %iv
  %va = load double, ptr %ga, align 8
  %vb = load double, ptr %gb, align 8
  %vc = load double, ptr %gc, align 8
  %mul = fmul contract double %va, %vb
  %f = call double @llvm.arithmetic.fence.f64(double %mul)
  %add = fadd contract double %f, %vc
  %gd = getelementptr inbounds double, ptr %dst, i64 %iv
  store double %add, ptr %gd, align 8
  %iv.next = add nuw nsw i64 %iv, 1
  %ec = icmp eq i64 %iv.next, %n
  br i1 %ec, label %exit, label %loop

exit:
  ret void
}
