; RUN: opt -mtriple=hexagon -mcpu=hexagonv83 -mattr=+audio \
; RUN: -passes=loop-vectorize -S --enable-hexagon-scalar-vectorization < %s | \
; RUN: FileCheck %s

; Test that a complex multiply loop is vectorized with v2f32 scalar SIMD.
; The loop performs: c_r[i] = a_r[i]*b_r[i] - a_i[i]*b_i[i]
;                    c_i[i] = a_r[i]*b_i[i] + a_i[i]*b_r[i]
; The functions after it check how casts involving floating-point vectors are
; priced on the scalar core.

define void @cmxmul(ptr noalias noundef readonly %a_r, ptr noalias noundef readonly %a_i, ptr noalias noundef readonly %b_r, ptr noalias noundef readonly %b_i, ptr noalias noundef writeonly %c_r, ptr noalias noundef writeonly %c_i, i32 noundef %N) #0 {
; CHECK-LABEL: define void @cmxmul(
; CHECK:       vector.body:
; CHECK-DAG:         [[WIDE_LOAD:%.*]] = load <2 x float>, ptr
; CHECK-DAG:         [[WIDE_LOAD1:%.*]] = load <2 x float>, ptr
; CHECK-DAG:         [[MUL1:%.*]] = fmul fast <2 x float>
; CHECK-DAG:         [[WIDE_LOAD2:%.*]] = load <2 x float>, ptr
; CHECK-DAG:         [[WIDE_LOAD3:%.*]] = load <2 x float>, ptr
; CHECK-DAG:         [[MUL2:%.*]] = fmul fast <2 x float>
; CHECK-DAG:         {{.*}} = fsub fast <2 x float>
; CHECK-DAG:         {{.*}} = fmul fast <2 x float>
; CHECK-DAG:         {{.*}} = fmul fast <2 x float>
; CHECK-DAG:         {{.*}} = fadd fast <2 x float>
entry:
  %cmp = icmp sgt i32 %N, 0
  br i1 %cmp, label %for.body, label %for.exit

for.body:
  %i = phi i32 [ %i.next, %for.body ], [ 0, %entry ]
  %gep.a_r = getelementptr inbounds nuw float, ptr %a_r, i32 %i
  %val.a_r = load float, ptr %gep.a_r, align 4
  %gep.b_r = getelementptr inbounds nuw float, ptr %b_r, i32 %i
  %val.b_r = load float, ptr %gep.b_r, align 4
  %mul.ar.br = fmul fast float %val.b_r, %val.a_r
  %gep.a_i = getelementptr inbounds nuw float, ptr %a_i, i32 %i
  %val.a_i = load float, ptr %gep.a_i, align 4
  %gep.b_i = getelementptr inbounds nuw float, ptr %b_i, i32 %i
  %val.b_i = load float, ptr %gep.b_i, align 4
  %mul.ai.bi = fmul fast float %val.b_i, %val.a_i
  %sub = fsub fast float %mul.ar.br, %mul.ai.bi
  %gep.c_r = getelementptr inbounds nuw float, ptr %c_r, i32 %i
  store float %sub, ptr %gep.c_r, align 4
  %mul.ar.bi = fmul fast float %val.b_i, %val.a_r
  %mul.ai.br = fmul fast float %val.a_i, %val.b_r
  %add = fadd fast float %mul.ar.bi, %mul.ai.br
  %gep.c_i = getelementptr inbounds nuw float, ptr %c_i, i32 %i
  store float %add, ptr %gep.c_i, align 4
  %i.next = add nuw nsw i32 %i, 1
  %exitcond = icmp eq i32 %i.next, %N
  br i1 %exitcond, label %for.exit, label %for.body

for.exit:
  ret void
}

; A cast between a v2i32 and a v2f32 is priced instead of rejected, so a loop
; that converts an integer operand vectorizes.
; CHECK-LABEL: define void @mul_by_int(
; CHECK:       vector.body:
; CHECK:         sitofp <2 x i32> {{.*}} to <2 x float>
; CHECK:         fmul fast <2 x float>
define void @mul_by_int(ptr noalias %a, ptr noalias %n, ptr noalias %c, i32 %len) {
entry:
  %cmp = icmp sgt i32 %len, 0
  br i1 %cmp, label %for.body, label %for.exit

for.body:
  %i = phi i32 [ %i.next, %for.body ], [ 0, %entry ]
  %gep.a = getelementptr inbounds nuw float, ptr %a, i32 %i
  %val.a = load float, ptr %gep.a, align 4
  %gep.n = getelementptr inbounds nuw i32, ptr %n, i32 %i
  %val.n = load i32, ptr %gep.n, align 4
  %conv = sitofp i32 %val.n to float
  %mul = fmul fast float %val.a, %conv
  %gep.c = getelementptr inbounds nuw float, ptr %c, i32 %i
  store float %mul, ptr %gep.c, align 4
  %i.next = add nuw nsw i32 %i, 1
  %exitcond = icmp eq i32 %i.next, %len
  br i1 %exitcond, label %for.exit, label %for.body

for.exit:
  ret void
}

; The scalar core has no <2 x double>, so a cast from it stays unsupported and
; this loop is not vectorized.
; CHECK-LABEL: define void @trunc_to_float(
; CHECK-NOT:   fptrunc <2 x double>
; CHECK:       ret void
define void @trunc_to_float(ptr noalias %a, ptr noalias %c, i32 %len) {
entry:
  %cmp = icmp sgt i32 %len, 0
  br i1 %cmp, label %for.body, label %for.exit

for.body:
  %i = phi i32 [ %i.next, %for.body ], [ 0, %entry ]
  %gep.a = getelementptr inbounds nuw double, ptr %a, i32 %i
  %val.a = load double, ptr %gep.a, align 8
  %conv = fptrunc double %val.a to float
  %gep.c = getelementptr inbounds nuw float, ptr %c, i32 %i
  store float %conv, ptr %gep.c, align 4
  %i.next = add nuw nsw i32 %i, 1
  %exitcond = icmp eq i32 %i.next, %len
  br i1 %exitcond, label %for.exit, label %for.body

for.exit:
  ret void
}

attributes #0 = { nounwind memory(argmem: readwrite) "target-cpu"="hexagonv83" "target-features"="+v83" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" }
