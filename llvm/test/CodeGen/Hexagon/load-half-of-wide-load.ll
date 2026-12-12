; RUN: llc -mtriple=hexagon -mv83 -mattr=+audio < %s | FileCheck %s

; A 32-bit load of either half of a 64-bit load on the same chain is replaced
; by the matching subregister of the 64-bit load.

; CHECK-LABEL: halves:
; CHECK:     r[[LO:[0-9]+]]:[[HI:[0-9]+]] = memd(r0+#0)
; CHECK-NOT: memw
; CHECK-NOT: memd(r0
; CHECK:     sfadd(r[[HI]],r[[LO]])
define float @halves(ptr %p, ptr %q) {
  %lo = load float, ptr %p, align 8
  %hp = getelementptr inbounds i8, ptr %p, i32 4
  %hi = load float, ptr %hp, align 4
  %d = load i64, ptr %p, align 8
  store i64 %d, ptr %q, align 8
  %r = fadd float %lo, %hi
  ret float %r
}

; The reporter's kernel: vsfmpy and the two sfmpy cross terms must share one
; memd per operand, so the loop has exactly two loads.
; CHECK-LABEL: cdot:
; CHECK:     loop0
; CHECK-COUNT-2: memd
; CHECK-NOT: memd
; CHECK:     :endloop0
define void @cdot(ptr noalias %A, ptr noalias %B, ptr noalias %res, i32 %n) {
entry:
  br label %loop

loop:
  %acc = phi double [ 0.0, %entry ], [ %acc.n, %loop ]
  %ri = phi float [ 0.0, %entry ], [ %ri.n, %loop ]
  %ir = phi float [ 0.0, %entry ], [ %ir.n, %loop ]
  %pa = phi ptr [ %A, %entry ], [ %pa.n, %loop ]
  %pb = phi ptr [ %B, %entry ], [ %pb.n, %loop ]
  %i = phi i32 [ 0, %entry ], [ %i.n, %loop ]
  %ar = load float, ptr %pa, align 8
  %pa4 = getelementptr inbounds i8, ptr %pa, i32 4
  %ai = load float, ptr %pa4, align 4
  %da = load double, ptr %pa, align 8
  %br = load float, ptr %pb, align 8
  %pb4 = getelementptr inbounds i8, ptr %pb, i32 4
  %bi = load float, ptr %pb4, align 4
  %db = load double, ptr %pb, align 8
  %acc.n = call double @llvm.hexagon.F7.vsffma(double %acc, double %da, double %db)
  %ri.n = call float @llvm.hexagon.F2.sffma(float %ri, float %ar, float %bi)
  %ir.n = call float @llvm.hexagon.F2.sffma(float %ir, float %ai, float %br)
  %pa.n = getelementptr i8, ptr %pa, i32 8
  %pb.n = getelementptr i8, ptr %pb, i32 8
  %i.n = add nsw i32 %i, 1
  %c = icmp slt i32 %i.n, %n
  br i1 %c, label %loop, label %exit

exit:
  store double %acc, ptr %res, align 8
  %r1 = getelementptr inbounds i8, ptr %res, i32 8
  store float %ri.n, ptr %r1, align 4
  %r2 = getelementptr inbounds i8, ptr %res, i32 12
  store float %ir.n, ptr %r2, align 4
  ret void
}

; Negative: a store between the loads puts them on different chains.
; CHECK-LABEL: clobbered:
; CHECK: memd(r0+#0)
; CHECK: memw(r0+#4)
define float @clobbered(ptr %p, ptr %q) {
  %d = load i64, ptr %p, align 8
  store i64 %d, ptr %q, align 8
  %hp = getelementptr inbounds i8, ptr %p, i32 4
  %hi = load float, ptr %hp, align 4
  ret float %hi
}

; Negative: volatile narrow load is kept.
; CHECK-LABEL: volatile_half:
; CHECK-DAG: memd(r0+#0)
; CHECK-DAG: memw(r0+#4)
define float @volatile_half(ptr %p, ptr %q) {
  %d = load i64, ptr %p, align 8
  %hp = getelementptr inbounds i8, ptr %p, i32 4
  %hi = load volatile float, ptr %hp, align 4
  store i64 %d, ptr %q, align 8
  ret float %hi
}

; Negative: offset 8 is outside the wide load.
; CHECK-LABEL: outside:
; CHECK-DAG: memd(r0+#0)
; CHECK-DAG: memw(r0+#8)
define float @outside(ptr %p, ptr %q) {
  %hp = getelementptr inbounds i8, ptr %p, i32 8
  %hi = load float, ptr %hp, align 4
  %d = load i64, ptr %p, align 8
  store i64 %d, ptr %q, align 8
  ret float %hi
}

declare double @llvm.hexagon.F7.vsffma(double, double, double)
declare float @llvm.hexagon.F2.sffma(float, float, float)
