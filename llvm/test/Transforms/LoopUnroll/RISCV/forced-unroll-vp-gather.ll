; RUN: opt -mtriple=riscv64 -mattr=+v -passes='loop-unroll,transform-warning' -S %s 2>&1 | FileCheck %s

; Ensure a loop containing legal RVV scalable vp.gather with a forced
; unroll_count pragma can compute its code-size cost, unroll by the requested
; factor, and avoid emitting a missed-transformation warning.

; CHECK-NOT: warning:
; CHECK-NOT: loop not unrolled

@table = external global [30625 x i8]

define <vscale x 2 x i64> @forced_unroll_vp_gather(ptr %p1, i64 %n) {
; CHECK-LABEL: define <vscale x 2 x i64> @forced_unroll_vp_gather(
; CHECK:       loop:
; CHECK:         call <vscale x 2 x i8> @llvm.vp.gather.nxv2i8.nxv2p0
; CHECK:         call <vscale x 2 x i8> @llvm.vp.gather.nxv2i8.nxv2p0
; CHECK:         call <vscale x 2 x i8> @llvm.vp.gather.nxv2i8.nxv2p0
; CHECK:         call <vscale x 2 x i8> @llvm.vp.gather.nxv2i8.nxv2p0
; CHECK-NOT:     call <vscale x 2 x i8> @llvm.vp.gather.nxv2i8.nxv2p0
; CHECK:       exit:
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %acc = phi <vscale x 2 x i64> [ zeroinitializer, %entry ], [ %merged, %loop ]
  %rem = phi i64 [ %n, %entry ], [ %rem.next, %loop ]
  %evl = call i32 @llvm.experimental.get.vector.length.i64(i64 %rem, i32 2, i1 true)
  %gep1 = getelementptr inbounds nuw [2 x i8], ptr %p1, i64 %iv
  %ld1 = call <vscale x 2 x i16> @llvm.vp.load.nxv2i16.p0(ptr align 2 %gep1, <vscale x 2 x i1> splat (i1 true), i32 %evl)
  %idx = zext <vscale x 2 x i16> %ld1 to <vscale x 2 x i64>
  %gep2 = getelementptr inbounds nuw i8, ptr @table, <vscale x 2 x i64> %idx
  %g = call <vscale x 2 x i8> @llvm.vp.gather.nxv2i8.nxv2p0(<vscale x 2 x ptr> align 1 %gep2, <vscale x 2 x i1> splat (i1 true), i32 %evl)
  %zg = zext <vscale x 2 x i8> %g to <vscale x 2 x i64>
  %acc.new = add <vscale x 2 x i64> %acc, %zg
  %merged = call <vscale x 2 x i64> @llvm.vp.merge.nxv2i64(<vscale x 2 x i1> splat (i1 true), <vscale x 2 x i64> %acc.new, <vscale x 2 x i64> %acc, i32 %evl)
  %evl64 = zext i32 %evl to i64
  %iv.next = add nuw i64 %evl64, %iv
  %rem.next = sub nuw i64 %rem, %evl64
  %done = icmp eq i64 %rem.next, 0
  br i1 %done, label %exit, label %loop, !llvm.loop !0

exit:
  ret <vscale x 2 x i64> %merged
}

!0 = distinct !{!0, !1, !2}
!1 = !{!"llvm.loop.isvectorized", i32 1}
!2 = !{!"llvm.loop.unroll.count", i32 4}
