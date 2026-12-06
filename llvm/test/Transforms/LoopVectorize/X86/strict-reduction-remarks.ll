; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64 -mcpu=haswell \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-missed=loop-vectorize \
; RUN:   -pass-remarks-analysis=loop-vectorize -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=ENABLED \
; RUN:     --implicit-check-not="cannot prove it is safe"
; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64 -mcpu=x86-64 \
; RUN:   -mattr=+avx2,+fma \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-missed=loop-vectorize \
; RUN:   -pass-remarks-analysis=loop-vectorize -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=ENABLED \
; RUN:     --implicit-check-not="cannot prove it is safe"
; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64 -mcpu=x86-64-v3 \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-missed=loop-vectorize \
; RUN:   -pass-remarks-analysis=loop-vectorize -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=ENABLED \
; RUN:     --implicit-check-not="cannot prove it is safe"
; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64 -mcpu=znver2 \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-missed=loop-vectorize \
; RUN:   -pass-remarks-analysis=loop-vectorize -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=ENABLED \
; RUN:     --implicit-check-not="cannot prove it is safe"
; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64 -mcpu=znver3 \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-missed=loop-vectorize \
; RUN:   -pass-remarks-analysis=loop-vectorize -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=ENABLED \
; RUN:     --implicit-check-not="cannot prove it is safe"
; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64 -mcpu=znver6 \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-missed=loop-vectorize \
; RUN:   -pass-remarks-analysis=loop-vectorize -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=ENABLED \
; RUN:     --implicit-check-not="cannot prove it is safe"
; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64 -mcpu=sapphirerapids \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-missed=loop-vectorize \
; RUN:   -pass-remarks-analysis=loop-vectorize -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=ENABLED \
; RUN:     --implicit-check-not="cannot prove it is safe"
; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64 -mcpu=pantherlake \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-missed=loop-vectorize \
; RUN:   -pass-remarks-analysis=loop-vectorize -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=ENABLED \
; RUN:     --implicit-check-not="cannot prove it is safe"
; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64 -mcpu=novalake \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-missed=loop-vectorize \
; RUN:   -pass-remarks-analysis=loop-vectorize -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=ENABLED \
; RUN:     --implicit-check-not="cannot prove it is safe"
; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64 -mcpu=znver4 \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-missed=loop-vectorize \
; RUN:   -pass-remarks-analysis=loop-vectorize -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=ENABLED \
; RUN:     --implicit-check-not="cannot prove it is safe"
; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64 -mcpu=znver5 \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-missed=loop-vectorize \
; RUN:   -pass-remarks-analysis=loop-vectorize -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=ENABLED \
; RUN:     --implicit-check-not="cannot prove it is safe"
; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64 -mcpu=x86-64-v4 \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-missed=loop-vectorize \
; RUN:   -pass-remarks-analysis=loop-vectorize -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=ENABLED \
; RUN:     --implicit-check-not="cannot prove it is safe"
; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64 -mcpu=alderlake \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-missed=loop-vectorize \
; RUN:   -pass-remarks-analysis=loop-vectorize -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=ENABLED \
; RUN:     --implicit-check-not="cannot prove it is safe"
; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64 -mcpu=haswell \
; RUN:   -force-ordered-reductions=false \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-missed=loop-vectorize \
; RUN:   -pass-remarks-analysis=loop-vectorize -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=DISABLED
; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64 -mcpu=haswell \
; RUN:   -mattr=-fast-ordered-reductions \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-missed=loop-vectorize \
; RUN:   -pass-remarks-analysis=loop-vectorize -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=DISABLED
; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64 -mcpu=sierraforest \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-missed=loop-vectorize \
; RUN:   -pass-remarks-analysis=loop-vectorize -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=DISABLED
; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64 -mcpu=gracemont \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-missed=loop-vectorize \
; RUN:   -pass-remarks-analysis=loop-vectorize -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=DISABLED
; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64 -mcpu=clearwaterforest \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-missed=loop-vectorize \
; RUN:   -pass-remarks-analysis=loop-vectorize -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=DISABLED
; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64 -mcpu=znver1 \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-missed=loop-vectorize \
; RUN:   -pass-remarks-analysis=loop-vectorize -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=DISABLED
; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64 -mcpu=grandridge \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-missed=loop-vectorize \
; RUN:   -pass-remarks-analysis=loop-vectorize -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=DISABLED
; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64 -mcpu=knm \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-missed=loop-vectorize \
; RUN:   -pass-remarks-analysis=loop-vectorize -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=DISABLED
; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64 -mcpu=c86-4g-m7 \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-missed=loop-vectorize \
; RUN:   -pass-remarks-analysis=loop-vectorize -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=DISABLED
; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64 -mcpu=x86-64-v2 \
; RUN:   -mattr=+avx2 \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-missed=loop-vectorize \
; RUN:   -pass-remarks-analysis=loop-vectorize -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=DISABLED
; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64 -mcpu=knl \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-missed=loop-vectorize \
; RUN:   -pass-remarks-analysis=loop-vectorize -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=DISABLED
; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64 -mcpu=x86-64 \
; RUN:   -mattr=+fast-ordered-reductions \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-missed=loop-vectorize \
; RUN:   -pass-remarks-analysis=loop-vectorize -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=DISABLED
; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64 -mcpu=bdver4 \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-missed=loop-vectorize \
; RUN:   -pass-remarks-analysis=loop-vectorize -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=DISABLED
; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64 -mcpu=sandybridge \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-missed=loop-vectorize \
; RUN:   -pass-remarks-analysis=loop-vectorize -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=DISABLED
; RUN: opt < %s -passes=loop-vectorize -mtriple=x86_64 \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-missed=loop-vectorize \
; RUN:   -pass-remarks-analysis=loop-vectorize -disable-output 2>&1 \
; RUN:   | FileCheck %s --check-prefix=DISABLED

; Ordered reductions are enabled by default on AVX2 subtargets whose tuning
; has fast-ordered-reductions (including the generic and x86-64-v3/v4 tunings
; used by -mavx2 and -march=x86-64-v3). There a strict reduction is no longer rejected
; for lack of reassociation; the cost model decides instead. Elsewhere, or with
; -force-ordered-reductions=false, the vectorizer still asks for -ffast-math or
; a pragma: knl, bdver4, znver1 and the E-core-only parts have AVX2 but not the
; tuning, and SSE2 with the tuning forced on has no AVX2.

; ENABLED: remark: {{.*}} vectorized loop (vectorization width: {{[0-9]+}}, interleaved count: {{[0-9]+}})
; DISABLED: remark: {{.*}} loop not vectorized: cannot prove it is safe to reorder floating-point operations
define float @strict_triple_product(ptr noalias readonly %a, ptr noalias readonly %b, ptr noalias readonly %c, i64 %n) {
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %sum = phi float [ 0.000000e+00, %entry ], [ %sum.next, %loop ]
  %pa = getelementptr inbounds float, ptr %a, i64 %iv
  %pb = getelementptr inbounds float, ptr %b, i64 %iv
  %pc = getelementptr inbounds float, ptr %c, i64 %iv
  %va = load float, ptr %pa, align 4
  %vb = load float, ptr %pb, align 4
  %vc = load float, ptr %pc, align 4
  %mul = fmul float %va, %vb
  %sum.next = call float @llvm.fmuladd.f32(float %mul, float %vc, float %sum)
  %iv.next = add nuw nsw i64 %iv, 1
  %done = icmp eq i64 %iv.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret float %sum.next
}

; ENABLED: remark: {{.*}} the cost-model indicates that vectorization is not beneficial
; DISABLED: remark: {{.*}} loop not vectorized: cannot prove it is safe to reorder floating-point operations
define float @strict_sum(ptr noalias readonly %a, i64 %n) {
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %sum = phi float [ 0.000000e+00, %entry ], [ %sum.next, %loop ]
  %pa = getelementptr inbounds float, ptr %a, i64 %iv
  %va = load float, ptr %pa, align 4
  %sum.next = fadd float %sum, %va
  %iv.next = add nuw nsw i64 %iv, 1
  %done = icmp eq i64 %iv.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret float %sum.next
}

; An unfused strict dot product is currently vectorized: the vector loop is
; costed as cheaper because the loads and fmul get cheaper per element, although
; both loops are bound by the same chain of fadds.
; ENABLED: remark: {{.*}} vectorized loop (vectorization width: {{[0-9]+}}, interleaved count: {{[0-9]+}})
; DISABLED: remark: {{.*}} loop not vectorized: cannot prove it is safe to reorder floating-point operations
define float @strict_dot_unfused(ptr noalias readonly %a, ptr noalias readonly %b, i64 %n) {
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %sum = phi float [ 0.000000e+00, %entry ], [ %sum.next, %loop ]
  %pa = getelementptr inbounds float, ptr %a, i64 %iv
  %pb = getelementptr inbounds float, ptr %b, i64 %iv
  %va = load float, ptr %pa, align 4
  %vb = load float, ptr %pb, align 4
  %mul = fmul float %va, %vb
  %sum.next = fadd float %sum, %mul
  %iv.next = add nuw nsw i64 %iv, 1
  %done = icmp eq i64 %iv.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret float %sum.next
}

declare float @llvm.fmuladd.f32(float, float, float)
