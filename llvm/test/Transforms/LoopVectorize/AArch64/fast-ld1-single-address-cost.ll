; RUN: opt -passes=loop-vectorize -mtriple=arm64-apple-macosx -mcpu=generic -debug-only=loop-vectorize -disable-output %s 2>&1 | FileCheck %s --check-prefixes=CHECK,SLOWLD1
; RUN: opt -passes=loop-vectorize -mtriple=arm64-apple-macosx -mcpu=generic -mattr=+fast-ld1-single -debug-only=loop-vectorize -disable-output %s 2>&1 | FileCheck %s --check-prefixes=CHECK,FASTLD1
; RUN: opt -passes=loop-vectorize -mtriple=arm64-apple-macosx -mcpu=apple-m1 -debug-only=loop-vectorize -disable-output %s 2>&1 | FileCheck %s --check-prefixes=CHECK,FASTLD1

; REQUIRES: asserts

; Two table lookups indexed by the same byte:
;   out[i] = f(lo[x[i]], hi[x[i]], t[i])
define void @lut_blend(ptr noalias %out, ptr noalias %x, ptr noalias %lo,
                       ptr noalias %hi, ptr noalias %t, i64 %n) {
; CHECK-LABEL: LV: Checking a loop in 'lut_blend'
; SLOWLD1:     Cost of 50 for VF 4: REPLICATE ir<%a> = load ir<%lo.addr>
; FASTLD1:     Cost of 12 for VF 4: REPLICATE ir<%a> = load ir<%lo.addr>
; SLOWLD1:     Cost of 50 for VF 4: REPLICATE ir<%b> = load ir<%hi.addr>
; FASTLD1:     Cost of 12 for VF 4: REPLICATE ir<%b> = load ir<%hi.addr>
; SLOWLD1:     LV: Selecting VF: 1.
; FASTLD1:     LV: Selecting VF: 16.
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %x.addr = getelementptr inbounds nuw i8, ptr %x, i64 %i
  %idx8 = load i8, ptr %x.addr, align 1
  %idx = zext i8 %idx8 to i64
  %lo.addr = getelementptr inbounds nuw float, ptr %lo, i64 %idx
  %a = load float, ptr %lo.addr, align 4
  %hi.addr = getelementptr inbounds nuw float, ptr %hi, i64 %idx
  %b = load float, ptr %hi.addr, align 4
  %t.addr = getelementptr inbounds nuw float, ptr %t, i64 %i
  %s = load float, ptr %t.addr, align 4
  %d = fsub float %b, %a
  %v = call float @llvm.fmuladd.f32(float %s, float %d, float %a)
  %p0 = call float @llvm.fmuladd.f32(float %v, float 2.500000e-01, float 5.000000e-01)
  %p1 = call float @llvm.fmuladd.f32(float %v, float %p0, float 1.000000e+00)
  %p2 = fmul float %v, %p1
  %ns = fneg float %s
  %q = call float @llvm.fmuladd.f32(float %ns, float 1.250000e-01, float 1.000000e+00)
  %r = fmul float %q, %p2
  %out.addr = getelementptr inbounds nuw float, ptr %out, i64 %i
  store float %r, ptr %out.addr, align 4
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

; Two fields of an 80-byte struct: a constant stride above 64 bytes:
;   out[i] = f(p[i].mass, p[i].charge, w[i])
define void @aos_fields(ptr noalias %out, ptr noalias %w, ptr noalias %p,
                        i64 %n) {
; CHECK-LABEL: LV: Checking a loop in 'aos_fields'
; SLOWLD1:     Cost of 50 for VF 4: REPLICATE ir<%m> = load ir<%mass.addr>
; FASTLD1:     Cost of 12 for VF 4: REPLICATE ir<%m> = load ir<%mass.addr>
; SLOWLD1:     Cost of 50 for VF 4: REPLICATE ir<%c> = load ir<%charge.addr>
; FASTLD1:     Cost of 12 for VF 4: REPLICATE ir<%c> = load ir<%charge.addr>
; SLOWLD1:     LV: Selecting VF: 1.
; FASTLD1:     LV: Selecting VF: 4.
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %elt = getelementptr inbounds nuw [80 x i8], ptr %p, i64 %i
  %mass.addr = getelementptr inbounds nuw i8, ptr %elt, i64 24
  %m = load float, ptr %mass.addr, align 4
  %charge.addr = getelementptr inbounds nuw i8, ptr %elt, i64 28
  %c = load float, ptr %charge.addr, align 4
  %mc = fmul float %m, %c
  %w.addr = getelementptr inbounds nuw float, ptr %w, i64 %i
  %wv = load float, ptr %w.addr, align 4
  %w15 = fmul float %wv, 1.500000e+00
  %e0 = call float @llvm.fmuladd.f32(float %mc, float 5.000000e-01, float %w15)
  %nc = fneg float %c
  %e1 = call float @llvm.fmuladd.f32(float %nc, float 2.500000e-01, float %m)
  %mm = fmul float %m, %m
  %c3 = fmul float %c, -3.000000e+00
  %e2 = call float @llvm.fmuladd.f32(float %mm, float 1.250000e-01, float %c3)
  %r = call float @llvm.fmuladd.f32(float %e0, float %e1, float %e2)
  %out.addr = getelementptr inbounds nuw float, ptr %out, i64 %i
  store float %r, ptr %out.addr, align 4
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}
