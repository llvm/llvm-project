; RUN: opt -S -passes=instcombine %s | FileCheck %s

; InstCombine preserves !enzyme_truetype via AAMDNodes when lowering a small
; memcpy into load + store.

declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly, ptr noalias readonly, i64, i1 immarg)

define void @memcpy_to_load_store(ptr noalias %dst, ptr noalias %src) {
; CHECK-LABEL: @memcpy_to_load_store(
; CHECK: load i64, ptr %src, align 8, !enzyme_truetype [[DOUBLE:![0-9]+]]
; CHECK: store i64 %{{.*}}, ptr %dst, align 8, !enzyme_truetype [[DOUBLE]]
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 8, i1 false), !enzyme_truetype !0
  ret void
}

; CHECK-DAG: [[DOUBLE]] = !{!"Float@double", i64 0}

!0 = !{!"Float@double", i64 0}
