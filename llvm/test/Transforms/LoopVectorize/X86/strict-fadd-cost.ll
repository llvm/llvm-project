; REQUIRES: asserts
; RUN: opt < %s -passes=loop-vectorize -debug-only=loop-vectorize \
; RUN:   -disable-output -force-ordered-reductions -hints-allow-reordering=false \
; RUN:   -force-vector-width=4 -force-vector-interleave=1 \
; RUN:   -mtriple=x86_64 -mcpu=haswell 2>&1 \
; RUN:   | FileCheck %s --check-prefixes=CHECK,CHECK-VF4
; RUN: opt < %s -passes=loop-vectorize -debug-only=loop-vectorize \
; RUN:   -disable-output -force-ordered-reductions -hints-allow-reordering=false \
; RUN:   -force-vector-width=8 -force-vector-interleave=1 \
; RUN:   -mtriple=x86_64 -mcpu=haswell 2>&1 \
; RUN:   | FileCheck %s --check-prefixes=CHECK,CHECK-VF8,HSW-VF8
; RUN: opt < %s -passes=loop-vectorize -debug-only=loop-vectorize \
; RUN:   -disable-output -force-ordered-reductions -hints-allow-reordering=false \
; RUN:   -force-vector-width=4 -force-vector-interleave=1 \
; RUN:   -mtriple=x86_64 -mcpu=znver5 2>&1 \
; RUN:   | FileCheck %s --check-prefixes=CHECK,CHECK-VF4
; RUN: opt < %s -passes=loop-vectorize -debug-only=loop-vectorize \
; RUN:   -disable-output -force-ordered-reductions -hints-allow-reordering=false \
; RUN:   -force-vector-width=8 -force-vector-interleave=1 \
; RUN:   -mtriple=x86_64 -mcpu=znver5 2>&1 \
; RUN:   | FileCheck %s --check-prefixes=CHECK,CHECK-VF8,ZN5-VF8
; RUN: opt < %s -passes=loop-vectorize -debug-only=loop-vectorize \
; RUN:   -disable-output -force-ordered-reductions -hints-allow-reordering=false \
; RUN:   -force-vector-width=16 -force-vector-interleave=1 \
; RUN:   -mtriple=x86_64 -mcpu=znver5 2>&1 \
; RUN:   | FileCheck %s --check-prefixes=CHECK,ZN5-VF16
; The latency cost is not limited to AVX2 subtargets: with
; -force-ordered-reductions it also applies to SSE2 and AVX1.
; RUN: opt < %s -passes=loop-vectorize -debug-only=loop-vectorize \
; RUN:   -disable-output -force-ordered-reductions -hints-allow-reordering=false \
; RUN:   -force-vector-width=4 -force-vector-interleave=1 \
; RUN:   -mtriple=x86_64 -mcpu=x86-64 2>&1 \
; RUN:   | FileCheck %s --check-prefixes=CHECK,SSE2
; RUN: opt < %s -passes=loop-vectorize -debug-only=loop-vectorize \
; RUN:   -disable-output -force-ordered-reductions -hints-allow-reordering=false \
; RUN:   -force-vector-width=4 -force-vector-interleave=1 \
; RUN:   -mtriple=x86_64 -mcpu=sandybridge 2>&1 \
; RUN:   | FileCheck %s --check-prefixes=CHECK,AVX1
; A tail-folded (masked) ordered reduction is costed the same way.
; RUN: opt < %s -passes=loop-vectorize -debug-only=loop-vectorize \
; RUN:   -disable-output -force-ordered-reductions -hints-allow-reordering=false \
; RUN:   -tail-folding-policy=must-fold-tail \
; RUN:   -force-vector-width=8 -force-vector-interleave=1 \
; RUN:   -mtriple=x86_64 -mcpu=haswell 2>&1 \
; RUN:   | FileCheck %s --check-prefixes=CHECK,MASKED

; An in-loop ordered fadd reduction is costed by its latency: N dependent
; scalar additions on the loop-carried path plus the lane extracts.
; CHECK-LABEL: LV: Checking a loop in 'fadd_strict'
; CHECK-VF4: Cost of 19 for VF 4: REDUCE ir<%add> = ir<%sum> + reduce.fadd (ir<%value>)
; CHECK-VF8: Cost of 39 for VF 8: REDUCE ir<%add> = ir<%sum> + reduce.fadd (ir<%value>)
; ZN5-VF16: Cost of 79 for VF 16: REDUCE ir<%add> = ir<%sum> + reduce.fadd (ir<%value>)
; SSE2: Cost of 15 for VF 4: REDUCE ir<%add> = ir<%sum> + reduce.fadd (ir<%value>)
; AVX1: Cost of 23 for VF 4: REDUCE ir<%add> = ir<%sum> + reduce.fadd (ir<%value>)
; MASKED: Cost of 39 for VF 8: REDUCE ir<%add> = ir<%sum> + reduce.fadd (ir<%value>, vp<{{.+}}>)

define float @fadd_strict(ptr noalias readonly %a, i64 %n) {
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %sum = phi float [ 0.000000e+00, %entry ], [ %add, %loop ]
  %address = getelementptr inbounds float, ptr %a, i64 %iv
  %value = load float, ptr %address, align 4
  %add = fadd float %sum, %value
  %iv.next = add nuw nsw i64 %iv, 1
  %done = icmp eq i64 %iv.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret float %add
}

; An ordered fmuladd reduction lowers to a vector fmul plus the same chain of
; dependent scalar additions, so it is costed the same way.
; CHECK-LABEL: LV: Checking a loop in 'fmuladd_strict'
; CHECK-VF4: Cost of 19 for VF 4: REDUCE ir<%muladd> = ir<%sum> + reduce.fmuladd (vp<{{.+}}>)
; CHECK-VF8: Cost of 39 for VF 8: REDUCE ir<%muladd> = ir<%sum> + reduce.fmuladd (vp<{{.+}}>)

define float @fmuladd_strict(ptr noalias readonly %a, i64 %n) {
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %sum = phi float [ 0.000000e+00, %entry ], [ %muladd, %loop ]
  %address = getelementptr inbounds float, ptr %a, i64 %iv
  %value = load float, ptr %address, align 4
  %muladd = tail call float @llvm.fmuladd.f32(float %value, float %value,
                                              float %sum)
  %iv.next = add nuw nsw i64 %iv, 1
  %done = icmp eq i64 %iv.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret float %muladd
}

; A double reduction pays the same latency per element.
; CHECK-LABEL: LV: Checking a loop in 'fadd_strict_double'
; v8f64 is split into two 256-bit halves on haswell, which saves one extract.
; CHECK-VF4: Cost of 19 for VF 4: REDUCE ir<%add> = ir<%sum> + reduce.fadd (ir<%value>)
; HSW-VF8: Cost of 38 for VF 8: REDUCE ir<%add> = ir<%sum> + reduce.fadd (ir<%value>)
; ZN5-VF8: Cost of 39 for VF 8: REDUCE ir<%add> = ir<%sum> + reduce.fadd (ir<%value>)
; ZN5-VF16: Cost of 78 for VF 16: REDUCE ir<%add> = ir<%sum> + reduce.fadd (ir<%value>)
; SSE2: Cost of 14 for VF 4: REDUCE ir<%add> = ir<%sum> + reduce.fadd (ir<%value>)
; AVX1: Cost of 23 for VF 4: REDUCE ir<%add> = ir<%sum> + reduce.fadd (ir<%value>)

define double @fadd_strict_double(ptr noalias readonly %a, i64 %n) {
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %sum = phi double [ 0.000000e+00, %entry ], [ %add, %loop ]
  %address = getelementptr inbounds double, ptr %a, i64 %iv
  %value = load double, ptr %address, align 8
  %add = fadd double %sum, %value
  %iv.next = add nuw nsw i64 %iv, 1
  %done = icmp eq i64 %iv.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %add
}

; Only the throughput cost is adjusted; the code-size cost used under minsize
; is unchanged.
; CHECK-LABEL: LV: Checking a loop in 'fadd_strict_minsize'
; CHECK-VF4: Cost of 7 for VF 4: REDUCE ir<%add> = ir<%sum> + reduce.fadd (ir<%value>, vp<{{.+}}>)
; CHECK-VF8: Cost of 15 for VF 8: REDUCE ir<%add> = ir<%sum> + reduce.fadd (ir<%value>, vp<{{.+}}>)
; ZN5-VF16: Cost of 31 for VF 16: REDUCE ir<%add> = ir<%sum> + reduce.fadd (ir<%value>, vp<{{.+}}>)

define float @fadd_strict_minsize(ptr noalias readonly %a, i64 %n) minsize {
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %sum = phi float [ 0.000000e+00, %entry ], [ %add, %loop ]
  %address = getelementptr inbounds float, ptr %a, i64 %iv
  %value = load float, ptr %address, align 4
  %add = fadd float %sum, %value
  %iv.next = add nuw nsw i64 %iv, 1
  %done = icmp eq i64 %iv.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret float %add
}

; A reassociable reduction is not ordered and keeps its throughput cost (1, or 2
; for a v4f32 fadd on SSE2).
; CHECK-LABEL: LV: Checking a loop in 'fadd_fast'
; CHECK: Cost of {{[12]}} for VF {{[0-9]+}}: WIDEN ir<%add> = fadd fast ir<%sum>, ir<%value>

define float @fadd_fast(ptr noalias readonly %a, i64 %n) {
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %sum = phi float [ 0.000000e+00, %entry ], [ %add, %loop ]
  %address = getelementptr inbounds float, ptr %a, i64 %iv
  %value = load float, ptr %address, align 4
  %add = fadd fast float %sum, %value
  %iv.next = add nuw nsw i64 %iv, 1
  %done = icmp eq i64 %iv.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret float %add
}

; The double fmuladd reduction is costed like the double fadd one.
; CHECK-LABEL: LV: Checking a loop in 'fmuladd_strict_double'
; CHECK-VF4: Cost of 19 for VF 4: REDUCE ir<%muladd> = ir<%sum> + reduce.fmuladd (vp<{{.+}}>)
; HSW-VF8: Cost of 38 for VF 8: REDUCE ir<%muladd> = ir<%sum> + reduce.fmuladd (vp<{{.+}}>)
; ZN5-VF8: Cost of 39 for VF 8: REDUCE ir<%muladd> = ir<%sum> + reduce.fmuladd (vp<{{.+}}>)
; ZN5-VF16: Cost of 78 for VF 16: REDUCE ir<%muladd> = ir<%sum> + reduce.fmuladd (vp<{{.+}}>)

define double @fmuladd_strict_double(ptr noalias readonly %a, i64 %n) {
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %sum = phi double [ 0.000000e+00, %entry ], [ %muladd, %loop ]
  %address = getelementptr inbounds double, ptr %a, i64 %iv
  %value = load double, ptr %address, align 8
  %muladd = tail call double @llvm.fmuladd.f64(double %value, double %value,
                                               double %sum)
  %iv.next = add nuw nsw i64 %iv, 1
  %done = icmp eq i64 %iv.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %muladd
}

declare float @llvm.fmuladd.f32(float, float, float)
declare double @llvm.fmuladd.f64(double, double, double)
