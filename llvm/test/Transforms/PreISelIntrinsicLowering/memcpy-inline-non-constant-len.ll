; REQUIRES: aarch64-registered-target || riscv-registered-target
; RUN: %if aarch64-registered-target %{ \
; RUN:   opt -mtriple=aarch64 -mattr=+sve -passes=pre-isel-intrinsic-lowering -S %s | FileCheck %s %}
; RUN: %if riscv-registered-target %{ \
; RUN:   opt -mtriple=riscv64 -mattr=+v -passes=pre-isel-intrinsic-lowering -S %s | FileCheck %s %}

; Check that variable-length memcpy.inline can be lowered into a loop of
; scalable vector loads and stores with a masked tail.

; Constant length memcpy.inline should be left unmodified.
define void @memcpy_const_len(ptr %dst, ptr %src) nounwind {
; CHECK-LABEL: define void @memcpy_const_len(
; CHECK-SAME: ptr [[DST:%.*]], ptr [[SRC:%.*]]) #[[ATTR0:[0-9]+]] {
; CHECK-NEXT:    call void @llvm.memcpy.inline.p0.p0.i64(ptr [[DST]], ptr [[SRC]], i64 32, i1 false)
; CHECK-NEXT:    tail call void @llvm.memcpy.inline.p0.p0.i64(ptr [[DST]], ptr [[SRC]], i64 32, i1 true)
; CHECK-NEXT:    ret void
;
  call void @llvm.memcpy.inline.p0.p0.i64(ptr %dst, ptr %src, i64 32, i1 0)
  tail call void @llvm.memcpy.inline.p0.p0.i64(ptr %dst, ptr %src, i64 32, i1 1)
  ret void
}

; The nonvolatile copy can be lowered into a loop of scalable vector loads and stores.
define void @memcpy_non_const_len(ptr %dst, ptr %src, i64 %len) nounwind {
; CHECK-LABEL: define void @memcpy_non_const_len(
; CHECK-SAME: ptr [[DST:%.*]], ptr [[SRC:%.*]], i64 [[LEN:%.*]]) #[[ATTR0]] {
; CHECK-NEXT:    br label %[[MEM_PH:.*]]
; CHECK:       [[MEM_PH]]:
; CHECK-NEXT:    [[TMP1:%.*]] = call i64 @llvm.vscale.i64()
; CHECK-NEXT:    [[TMP2:%.*]] = mul nuw i64 [[TMP1]], 16
; CHECK-NEXT:    [[TMP5:%.*]] = icmp ugt i64 [[LEN]], [[TMP2]]
; CHECK-NEXT:    br i1 [[TMP5]], label %[[MEM_EXPLOOP:.*]], label %[[MEM_EPILOG:.*]]
; CHECK:       [[MEM_EXPLOOP]]:
; CHECK-NEXT:    [[TMP6:%.*]] = phi ptr [ [[DST]], %[[MEM_PH]] ], [ [[TMP11:%.*]], %[[MEM_EXPLOOP]] ]
; CHECK-NEXT:    [[TMP7:%.*]] = phi ptr [ [[SRC]], %[[MEM_PH]] ], [ [[TMP10:%.*]], %[[MEM_EXPLOOP]] ]
; CHECK-NEXT:    [[TMP8:%.*]] = phi i64 [ [[LEN]], %[[MEM_PH]] ], [ [[TMP12:%.*]], %[[MEM_EXPLOOP]] ]
; CHECK-NEXT:    [[TMP9:%.*]] = load <vscale x 16 x i8>, ptr [[TMP7]], align 1
; CHECK-NEXT:    store <vscale x 16 x i8> [[TMP9]], ptr [[TMP6]], align 1
; CHECK-NEXT:    [[TMP10]] = getelementptr i8, ptr [[TMP7]], i64 [[TMP2]]
; CHECK-NEXT:    [[TMP11]] = getelementptr i8, ptr [[TMP6]], i64 [[TMP2]]
; CHECK-NEXT:    [[TMP12]] = sub nuw i64 [[TMP8]], [[TMP2]]
; CHECK-NEXT:    [[TMP13:%.*]] = icmp ugt i64 [[TMP12]], [[TMP2]]
; CHECK-NEXT:    br i1 [[TMP13]], label %[[MEM_EXPLOOP]], label %[[MEM_EPILOG]]
; CHECK:       [[MEM_EPILOG]]:
; CHECK-NEXT:    [[TMP15:%.*]] = phi ptr [ [[DST]], %[[MEM_PH]] ], [ [[TMP11]], %[[MEM_EXPLOOP]] ]
; CHECK-NEXT:    [[TMP18:%.*]] = phi ptr [ [[SRC]], %[[MEM_PH]] ], [ [[TMP10]], %[[MEM_EXPLOOP]] ]
; CHECK-NEXT:    [[TMP16:%.*]] = phi i64 [ [[LEN]], %[[MEM_PH]] ], [ [[TMP12]], %[[MEM_EXPLOOP]] ]
; CHECK-NEXT:    [[LANES:%.*]] = trunc i64 [[TMP16]] to i32
; CHECK-NEXT:    [[TMP17:%.*]] = call <vscale x 16 x i1> @llvm.get.active.lane.mask.nxv16i1.i32(i32 0, i32 [[LANES]])
; CHECK-NEXT:    [[TMP20:%.*]] = call <vscale x 16 x i8> @llvm.masked.load.nxv16i8.p0(ptr align 1 [[TMP18]], <vscale x 16 x i1> [[TMP17]], <vscale x 16 x i8> poison)
; CHECK-NEXT:    call void @llvm.masked.store.nxv16i8.p0(<vscale x 16 x i8> [[TMP20]], ptr align 1 [[TMP15]], <vscale x 16 x i1> [[TMP17]])
; CHECK-NEXT:    br label %[[MEM_PH1:.*]]
; CHECK:       [[MEM_PH1]]:
; CHECK-NEXT:    ret void
;
  call void @llvm.memcpy.inline.p0.p0.i64(ptr %dst, ptr %src, i64 %len, i1 0)
  ret void
}

; The volatile copy must preserve volatile accesses and cannot use masked loads and stores.
; Keep it unchanged.
define void @memcpy_volatile(ptr %dst, ptr %src, i64 %len) nounwind {
; CHECK-LABEL: define void @memcpy_volatile(
; CHECK-NOT: vscale
; CHECK: load volatile
; CHECK: store volatile
  tail call void @llvm.memcpy.inline.p0.p0.i64(ptr %dst, ptr %src, i64 %len, i1 1)
  ret void
}

; Scalable-vector support does not override noimplicitfloat, therefore do not generate
; scalable vector loads and stores with noimplicitfloat attribute.
define void @memcpy_noimplicitfloat(ptr %dst, ptr %src, i64 %len) noimplicitfloat {
; CHECK-LABEL: define void @memcpy_noimplicitfloat(
; CHECK-NOT: vscale
  call void @llvm.memcpy.inline.p0.p0.i64(ptr %dst, ptr %src, i64 %len, i1 0)
  ret void
}

; The stride is 16 * vscale bytes. Check that both the loop and the masked
; tail use the alignment guaranteed by the 16-byte minimum stride.
define void @memcpy_overaligned(ptr %dst, ptr %src, i64 %len) {
; CHECK-LABEL: define void @memcpy_overaligned(
; CHECK: load <vscale x 16 x i8>, ptr {{.*}}, align 16
; CHECK-NEXT: store <vscale x 16 x i8> {{.*}}, ptr {{.*}}, align 16
; CHECK: call <vscale x 16 x i8> @llvm.masked.load.nxv16i8.p0(ptr align 16
; CHECK-NEXT: call void @llvm.masked.store.nxv16i8.p0({{.*}}, ptr align 16
  call void @llvm.memcpy.inline.p0.p0.i64(ptr align 32 %dst, ptr align 64 %src, i64 %len, i1 false)
  ret void
}

; Alignments below the minimum stride remain valid on both pointers.
define void @memcpy_underaligned(ptr %dst, ptr %src, i64 %len) {
; CHECK-LABEL: define void @memcpy_underaligned(
; CHECK: load <vscale x 16 x i8>, ptr {{.*}}, align 8
; CHECK-NEXT: store <vscale x 16 x i8> {{.*}}, ptr {{.*}}, align 4
; CHECK: call <vscale x 16 x i8> @llvm.masked.load.nxv16i8.p0(ptr align 8
; CHECK-NEXT: call void @llvm.masked.store.nxv16i8.p0({{.*}}, ptr align 4
  call void @llvm.memcpy.inline.p0.p0.i64(ptr align 4 %dst, ptr align 8 %src, i64 %len, i1 false)
  ret void
}

; Scalable-vector support must not turn element-wise atomic copies into
; ordinary vector loads and stores.
define void @memcpy_atomic(ptr %dst, ptr %src, i64 %len) {
; CHECK-LABEL: define void @memcpy_atomic(
; CHECK-NEXT: call void @llvm.memcpy.element.unordered.atomic.p0.p0.i64(ptr align 4 %dst, ptr align 4 %src, i64 %len, i32 4)
; CHECK-NEXT: ret void
  call void @llvm.memcpy.element.unordered.atomic.p0.p0.i64(ptr align 4 %dst, ptr align 4 %src, i64 %len, i32 4)
  ret void
}
