; REQUIRES: aarch64-registered-target || x86-registered-target
; RUN: %if aarch64-registered-target %{ \
; RUN:   opt -mtriple=aarch64 -passes=pre-isel-intrinsic-lowering -S < %s | FileCheck -DINDEX=i64 %s %}

; RUN: %if x86-registered-target %{ \
; RUN:   opt -mtriple=x86_64 -passes=pre-isel-intrinsic-lowering -S < %s | FileCheck -DINDEX=i64 %s && \
; RUN:   opt -mtriple=i386 -passes=pre-isel-intrinsic-lowering -S < %s | FileCheck -DINDEX=i32 %s %}

; A variable-length memcpy.inline is expanded into a loop that does byte-wise copying.
; For a memcpy length of 129, sign-extending an i8 loop index would access offset -128
; on the last iteration.
; FIXME: The loop offset must stay non-negative.
define void @memcpy_inline_bytewise(ptr %dst, ptr %src, i8 %len) {
; CHECK-LABEL: @memcpy_inline_bytewise(
; CHECK: [[IV:%.*]] = phi i8 [ 0,
; CHECK: [[SRC_IDX:%.*]] = sext i8 [[IV]] to [[INDEX]]
; CHECK: [[SRC:%.*]] = getelementptr inbounds i8, ptr %src, [[INDEX]] [[SRC_IDX]]
; CHECK: [[BYTE:%.*]] = load i8, ptr [[SRC]]
; CHECK: [[DST_IDX:%.*]] = sext i8 [[IV]] to [[INDEX]]
; CHECK: [[DST:%.*]] = getelementptr inbounds i8, ptr %dst, [[INDEX]] [[DST_IDX]]
; CHECK: store i8 [[BYTE]], ptr [[DST]]
; CHECK: [[NEXT:%.*]] = add i8 [[IV]], 1
; CHECK: icmp ult i8 [[NEXT]], %len
  call void @llvm.memcpy.inline.p0.p0.i8(ptr %dst, ptr %src, i8 %len, i1 false)
  ret void
}

; A variable-length memset.inline has the same issue.
define void @memset_inline_bytewise(ptr %dst, i8 %value, i8 %len) {
; CHECK-LABEL: @memset_inline_bytewise(
; CHECK: [[IV:%.*]] = phi i8 [ 0,
; CHECK: [[DST_IDX:%.*]] = sext i8 [[IV]] to [[INDEX]]
; CHECK: [[DST:%.*]] = getelementptr inbounds i8, ptr %dst, [[INDEX]] [[DST_IDX]]
; CHECK: store i8 %value, ptr [[DST]]
; CHECK: [[NEXT:%.*]] = add i8 [[IV]], 1
; CHECK: icmp ult i8 [[NEXT]], %len
  call void @llvm.memset.inline.p0.i8(ptr %dst, i8 %value, i8 %len, i1 false)
  ret void
}
