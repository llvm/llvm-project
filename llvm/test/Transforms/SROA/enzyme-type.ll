; RUN: opt -S -passes=sroa %s | FileCheck %s

; SROA shifts and clips !enzyme_truetype when splitting a memcpy into loads or
; smaller memcpys.

declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly, ptr noalias readonly, i64, i1 immarg)

define { double, i64 } @split_memcpy_to_loads(ptr %src) {
; CHECK-LABEL: @split_memcpy_to_loads(
; CHECK: load double, ptr %src, align 8, !enzyme_truetype [[DOUBLE:![0-9]+]]
; CHECK: load i64, ptr %{{.*}}, align 8, !enzyme_truetype [[INT:![0-9]+]]
  %tmp = alloca { double, i64 }, align 8
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %tmp, ptr align 8 %src, i64 16, i1 false), !enzyme_truetype !0
  %a = load double, ptr %tmp, align 8
  %p1 = getelementptr inbounds { double, i64 }, ptr %tmp, i32 0, i32 1
  %b = load i64, ptr %p1, align 8
  %r0 = insertvalue { double, i64 } poison, double %a, 0
  %r1 = insertvalue { double, i64 } %r0, i64 %b, 1
  ret { double, i64 } %r1
}

; When SROA splits a 20-byte memcpy into a 12-byte prefix memcpy and an 8-byte
; tail load, the prefix memcpy clips out-of-bounds offsets (>= 12) and the tail
; load shifts to offset 0.
define double @split_memcpy_prefix_clip(ptr %src, ptr %out) {
; CHECK-LABEL: @split_memcpy_prefix_clip(
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %{{.*}}, ptr align 8 %src, i64 12, i1 false), !enzyme_truetype [[PREFIX:![0-9]+]]
; CHECK: load double, ptr %{{.*}}, align 4, !enzyme_truetype [[DOUBLE]]
  %tmp = alloca [20 x i8], align 8
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %tmp, ptr align 8 %src, i64 20, i1 false), !enzyme_truetype !1
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %out, ptr align 8 %tmp, i64 12, i1 true)
  %hi = getelementptr inbounds i8, ptr %tmp, i64 12
  %v = load double, ptr %hi, align 4
  ret double %v
}

; CHECK-DAG: [[DOUBLE]] = !{!"Float@double", i64 0}
; CHECK-DAG: [[INT]] = !{!"Integer", i64 0}
; CHECK-DAG: [[PREFIX]] = !{!"Float@double", i64 0, !"Integer", i64 8}

!0 = !{!"Float@double", i64 0, !"Integer", i64 8}
!1 = !{!"Float@double", i64 0, !"Integer", i64 8, !"Float@double", i64 12}
