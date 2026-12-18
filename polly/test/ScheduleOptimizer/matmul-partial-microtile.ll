; DEFINE: %{matmul} = opt %loadNPMPolly '-passes=polly<no-default-opts;opt-isl>' \
; DEFINE:     -plugin-arg=Polly,-polly-target-throughput-vector-fma=1 \
; DEFINE:     -plugin-arg=Polly,-polly-target-latency-vector-fma=8 \
; DEFINE:     -plugin-arg=Polly,-polly-target-1st-cache-level-associativity=8 \
; DEFINE:     -plugin-arg=Polly,-polly-target-2nd-cache-level-associativity=8 \
; DEFINE:     -plugin-arg=Polly,-polly-target-vector-register-bitwidth=256 \
; DEFINE:     -plugin-arg=Polly,-polly-target-1st-cache-level-size=1024 -S
; DEFINE: %{L2} = -plugin-arg=Polly,-polly-target-2nd-cache-level-size
; RUN: %{matmul} %{L2}=960 < %s | FileCheck %s
; RUN: %{matmul} %{L2}=960 \
; RUN:     -plugin-arg=Polly,-polly-pattern-matching-max-stack-array-size=512 \
; RUN:     < %s | FileCheck %s --check-prefix=HEAP
; RUN: %{matmul} %{L2}=256 < %s | FileCheck %s --check-prefix=SMALL
; RUN: %{matmul} %{L2}=1024 < %s | FileCheck %s
;
; Mr is 4. Both Mc = 11 and Mc = 12 need three microtiles, although only
; the latter fills the last one. With Mc = 11 the partial microtile pushes
; Packed_A past the 512-byte stack limit. Mc = 3 needs one partial microtile.
;
; CHECK-LABEL: define void @matmul(
; CHECK: %Packed_A = alloca [3 x [8 x [4 x double]]]
; HEAP-LABEL: define void @matmul(
; HEAP: %Packed_A = tail call ptr @malloc(i64 768)
; SMALL-LABEL: define void @matmul(
; SMALL: %Packed_A = alloca [1 x
;
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"
define void @matmul(ptr noalias %A, ptr noalias %B, ptr noalias %C) {
entry:
  br label %outer
outer:
  %i = phi i64 [ 0, %entry ], [ %inext, %outerend ]
  br label %middle
middle:
  %j = phi i64 [ 0, %outer ], [ %jnext, %middleend ]
  %cp = getelementptr inbounds [8 x double], ptr %C, i64 %i, i64 %j
  br label %inner
inner:
  %k = phi i64 [ 0, %middle ], [ %knext, %inner ]
  %ap = getelementptr inbounds [8 x double], ptr %A, i64 %i, i64 %k
  %bp = getelementptr inbounds [8 x double], ptr %B, i64 %k, i64 %j
  %a = load double, ptr %ap, align 8
  %b = load double, ptr %bp, align 8
  %c = load double, ptr %cp, align 8
  %prod = fmul double %a, %b
  %sum = fadd double %c, %prod
  store double %sum, ptr %cp, align 8
  %knext = add nuw nsw i64 %k, 1
  %kcond = icmp ne i64 %knext, 8
  br i1 %kcond, label %inner, label %middleend
middleend:
  %jnext = add nuw nsw i64 %j, 1
  %jcond = icmp ne i64 %jnext, 8
  br i1 %jcond, label %middle, label %outerend
outerend:
  %inext = add nuw nsw i64 %i, 1
  %icond = icmp ne i64 %inext, 16
  br i1 %icond, label %outer, label %exit
exit:
  ret void
}
