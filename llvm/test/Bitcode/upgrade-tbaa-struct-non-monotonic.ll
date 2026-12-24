; RUN: llvm-dis < %s.bc | FileCheck %s
; RUN: opt -passes=verify -disable-output < %s.bc
; RUN: verify-uselistorder < %s.bc
;
; Test that !tbaa.struct metadata with decreasing field offsets (as older Clang
; versions emitted for unions) is dropped on bitcode load, while valid
; non-decreasing !tbaa.struct metadata is preserved.

define void @copy_union(ptr %dst, ptr %src) {
; CHECK-LABEL: define void @copy_union(
; CHECK-NEXT: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 24, i1 false){{$}}
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 24, i1 false), !tbaa.struct !0
  ret void
}

define void @copy_valid(ptr %dst, ptr %src) {
; CHECK-LABEL: define void @copy_valid(
; CHECK-NEXT: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 24, i1 false), !tbaa.struct [[VALID:![0-9]+]]
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 24, i1 false), !tbaa.struct !5
  ret void
}

declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)

; Non-monotonic offsets (0, 8, 16, 0) as emitted by Clang 18 for a union of
; struct { long a, b, c; } and char raw[24].
!0 = !{i64 0, i64 8, !1, i64 8, i64 8, !1, i64 16, i64 8, !1, i64 0, i64 24, !4}
!1 = !{!2, !2, i64 0}
!2 = !{!"long", !3, i64 0}
!3 = !{!"omnipotent char", !6, i64 0}
!4 = !{!3, !3, i64 0}
!5 = !{i64 0, i64 8, !1, i64 8, i64 8, !1, i64 16, i64 8, !1}
!6 = !{!"Simple C++ TBAA"}

; CHECK: [[VALID]] = !{i64 0, i64 8, !{{[0-9]+}}, i64 8, i64 8, !{{[0-9]+}}, i64 16, i64 8, !{{[0-9]+}}}
