; RUN: opt -mtriple=amdgpu-amd-amdhsa -passes=pre-isel-intrinsic-lowering \
; RUN:   -mem-intrinsic-expand-size=0 -amdgpu-memcpy-loop-unroll=1 -S %s | FileCheck %s

; llvm.memcpy of 145 bytes is expanded into a main loop of 16-byte copies, followed by a
; residual copy of 1 byte. There are two issues:
; 1) The getelementptr indices in the main loop is a sign-extended i8. In the
; last iteration where the getelementptr index is supposed to be 128, sext i8
; of 128 produces −128, causing incorrect memory access.
; 2) The residual copy should be at offset 144 but the getelementptr index is
; -112 which is incorrect, due to sign-extension of the i8 offset 144.
; FIXME: Both loop and residual offsets must stay non-negative.
define void @memcpy_constant(ptr addrspace(3) %dst, ptr addrspace(3) %src) {
; CHECK-LABEL: @memcpy_constant(
;
; Main loop (nine 16-byte copies, the last at offset 128).
; CHECK: [[IV:%.*]] = phi i8
; CHECK: [[SRC_IDX:%.*]] = sext i8 [[IV]] to i32
; CHECK: getelementptr inbounds i8, ptr addrspace(3) %src, i32 [[SRC_IDX]]
; CHECK: [[DST_IDX:%.*]] = sext i8 [[IV]] to i32
; CHECK: getelementptr inbounds i8, ptr addrspace(3) %dst, i32 [[DST_IDX]]
; CHECK: [[NEXT:%.*]] = add i8 [[IV]], 16
; The unsigned comparison treats i8 -112 as 144.
; CHECK: icmp ult i8 [[NEXT]], -112
;
; Residual copy (one byte at offset 144).
; Here i32 -112 points 112 bytes before each buffer.
; CHECK: getelementptr inbounds i8, ptr addrspace(3) %src, i32 -112
; CHECK: getelementptr inbounds i8, ptr addrspace(3) %dst, i32 -112
  call void @llvm.memcpy.p3.p3.i8(ptr addrspace(3) %dst, ptr addrspace(3) %src, i8 145, i1 false)
  ret void
}

; memset has the same issue.
define void @memset_constant(ptr addrspace(3) %dst) {
; CHECK-LABEL: @memset_constant(
;
; Main loop (nine 16-byte stores, the last at offset 128).
; CHECK: [[IV:%.*]] = phi i8
; CHECK: [[DST_IDX:%.*]] = sext i8 [[IV]] to i32
; CHECK: getelementptr inbounds i8, ptr addrspace(3) %dst, i32 [[DST_IDX]]
; CHECK: [[NEXT:%.*]] = add i8 [[IV]], 16
; CHECK: icmp ult i8 [[NEXT]], -112
;
; Residual store (one byte at offset 144).
; CHECK: getelementptr inbounds i8, ptr addrspace(3) %dst, i32 -112
  call void @llvm.memset.p3.i8(ptr addrspace(3) %dst, i8 0, i8 145, i1 false)
  ret void
}

; Variable-length memcpy has a main loop and a residual loop, where the byte
; offset in the residual loop has the same issue as in the main loop.
; Both the main loop and the residual loop need unsigned byte offsets.
define void @memcpy_variable(ptr addrspace(3) %dst, ptr addrspace(3) %src, i8 %len) {
; CHECK-LABEL: @memcpy_variable(
; CHECK: [[REM:%.*]] = and i8 %len, 15
; CHECK: [[END:%.*]] = sub i8 %len, [[REM]]
;
; Main loop (16 bytes per iteration).
; CHECK: [[IV:%.*]] = phi i8
; CHECK: [[SRC_IDX:%.*]] = sext i8 [[IV]] to i32
; CHECK: getelementptr inbounds i8, ptr addrspace(3) %src, i32 [[SRC_IDX]]
; CHECK: [[DST_IDX:%.*]] = sext i8 [[IV]] to i32
; CHECK: getelementptr inbounds i8, ptr addrspace(3) %dst, i32 [[DST_IDX]]
;
; Residual loop (one byte per iteration).
; CHECK: [[TAIL:%.*]] = phi i8
; CHECK: [[OFFSET:%.*]] = add i8 [[END]], [[TAIL]]
; CHECK: [[SRC_TAIL:%.*]] = sext i8 [[OFFSET]] to i32
; CHECK: getelementptr inbounds i8, ptr addrspace(3) %src, i32 [[SRC_TAIL]]
; CHECK: [[DST_TAIL:%.*]] = sext i8 [[OFFSET]] to i32
; CHECK: getelementptr inbounds i8, ptr addrspace(3) %dst, i32 [[DST_TAIL]]
  call void @llvm.memcpy.p3.p3.i8(ptr addrspace(3) %dst, ptr addrspace(3) %src, i8 %len, i1 false)
  ret void
}

; Variable-length memset has the same issue as variable length memcpy.
define void @memset_variable(ptr addrspace(3) %dst, i8 %len) {
; CHECK-LABEL: @memset_variable(
; CHECK: [[REM:%.*]] = and i8 %len, 15
; CHECK: [[END:%.*]] = sub i8 %len, [[REM]]
;
; Main loop (16 bytes per iteration).
; CHECK: [[IV:%.*]] = phi i8
; CHECK: [[DST_IDX:%.*]] = sext i8 [[IV]] to i32
; CHECK: getelementptr inbounds i8, ptr addrspace(3) %dst, i32 [[DST_IDX]]
;
; Residual loop (one byte per iteration).
; CHECK: [[TAIL:%.*]] = phi i8
; CHECK: [[OFFSET:%.*]] = add i8 [[END]], [[TAIL]]
; CHECK: [[DST_TAIL:%.*]] = sext i8 [[OFFSET]] to i32
; CHECK: getelementptr inbounds i8, ptr addrspace(3) %dst, i32 [[DST_TAIL]]
  call void @llvm.memset.p3.i8(ptr addrspace(3) %dst, i8 0, i8 %len, i1 false)
  ret void
}

; Local (AS3) and global (AS1) memory cannot alias, so memmove lowers as
; memcpy and has the same issues as memcpy_constant().
define void @memmove_constant_noalias(ptr addrspace(1) %dst, ptr addrspace(3) %src) {
; CHECK-LABEL: @memmove_constant_noalias(
;
; Main loop (16 bytes per iteration).
; CHECK: static-memcpy-expansion-main-body:
; CHECK: [[IV:%.*]] = phi i8
; CHECK: [[SRC_IDX:%.*]] = sext i8 [[IV]] to i32
; CHECK: getelementptr inbounds i8, ptr addrspace(3) %src, i32 [[SRC_IDX]]
; CHECK: [[DST_IDX:%.*]] = sext i8 [[IV]] to i64
; CHECK: getelementptr inbounds i8, ptr addrspace(1) %dst, i64 [[DST_IDX]]
;
; Residual copy (one byte at offset 144).
; CHECK: getelementptr inbounds i8, ptr addrspace(3) %src, i32 -112
; CHECK: getelementptr inbounds i8, ptr addrspace(1) %dst, i64 -112
  call void @llvm.memmove.p1.p3.i8(ptr addrspace(1) %dst, ptr addrspace(3) %src, i8 145, i1 false)
  ret void
}

; A variable-length move between disjoint address spaces also lowers
; as memcpy and has the same issues as memcpy_variable().
define void @memmove_variable_noalias(ptr addrspace(1) %dst, ptr addrspace(3) %src, i8 %len) {
; CHECK-LABEL: @memmove_variable_noalias(
; CHECK: [[REM:%.*]] = and i8 %len, 15
; CHECK: [[END:%.*]] = sub i8 %len, [[REM]]
;
; Main loop (16 bytes per iteration).
; CHECK: dynamic-memcpy-expansion-main-body:
; CHECK: [[IV:%.*]] = phi i8
; CHECK: [[SRC_IDX:%.*]] = sext i8 [[IV]] to i32
; CHECK: getelementptr inbounds i8, ptr addrspace(3) %src, i32 [[SRC_IDX]]
; CHECK: [[DST_IDX:%.*]] = sext i8 [[IV]] to i64
; CHECK: getelementptr inbounds i8, ptr addrspace(1) %dst, i64 [[DST_IDX]]
;
; Residual loop (one byte per iteration).
; CHECK: [[TAIL:%.*]] = phi i8
; CHECK: [[OFFSET:%.*]] = add i8 [[END]], [[TAIL]]
; CHECK: [[SRC_IDX:%.*]] = sext i8 [[OFFSET]] to i32
; CHECK: getelementptr inbounds i8, ptr addrspace(3) %src, i32 [[SRC_IDX]]
; CHECK: [[DST_IDX:%.*]] = sext i8 [[OFFSET]] to i64
; CHECK: getelementptr inbounds i8, ptr addrspace(1) %dst, i64 [[DST_IDX]]
  call void @llvm.memmove.p1.p3.i8(ptr addrspace(1) %dst, ptr addrspace(3) %src, i8 %len, i1 false)
  ret void
}

; A flat pointer (AS0) can alias a local pointer (AS3). For constant length
; memmove that may overlap, correct offsets should be generated for the main
; loop and the residual copy for both copy directions.
define void @memmove_constant_mayalias(ptr %dst, ptr addrspace(3) %src) {
; CHECK-LABEL: @memmove_constant_mayalias(
; CHECK: icmp ult ptr addrspace(3) %src,
;
; Backward residual copy (one byte at offset 144).
; CHECK: memmove_bwd_residual:
; CHECK: getelementptr inbounds i8, ptr addrspace(3) %src, i32 -112
; CHECK: getelementptr inbounds i8, ptr %dst, i64 -112
;
; Backward main loop (16 bytes per iteration).
; CHECK: memmove_bwd_loop:
; CHECK: [[BWD_IV:%.*]] = phi i8 {{.*}}[ -112,
; CHECK: [[BWD_INDEX:%.*]] = sub i8 [[BWD_IV]], 16
; CHECK: [[SRC_IDX:%.*]] = sext i8 [[BWD_INDEX]] to i32
; CHECK: getelementptr inbounds i8, ptr addrspace(3) %src, i32 [[SRC_IDX]]
; CHECK: [[DST_IDX:%.*]] = sext i8 [[BWD_INDEX]] to i64
; CHECK: getelementptr inbounds i8, ptr %dst, i64 [[DST_IDX]]
;
; Forward main loop (16 bytes per iteration).
; CHECK: memmove_fwd_loop:
; CHECK: [[FWD_IV:%.*]] = phi i8
; CHECK: [[SRC_IDX:%.*]] = sext i8 [[FWD_IV]] to i32
; CHECK: getelementptr inbounds i8, ptr addrspace(3) %src, i32 [[SRC_IDX]]
; CHECK: [[DST_IDX:%.*]] = sext i8 [[FWD_IV]] to i64
; CHECK: getelementptr inbounds i8, ptr %dst, i64 [[DST_IDX]]
; CHECK: [[NEXT:%.*]] = add i8 [[FWD_IV]], 16
; CHECK: icmp eq i8 [[NEXT]], -112
;
; Forward residual copy (one byte at offset 144).
; CHECK: memmove_fwd_residual:
; CHECK: getelementptr inbounds i8, ptr addrspace(3) %src, i32 -112
; CHECK: getelementptr inbounds i8, ptr %dst, i64 -112
  call void @llvm.memmove.p0.p3.i8(ptr %dst, ptr addrspace(3) %src, i8 145, i1 false)
  ret void
}

; For variable length memmove that may overlap, correct offsets should be
; generated for the main and residual loops in both directions.
define void @memmove_variable_mayalias(ptr %dst, ptr addrspace(3) %src, i8 %len) {
; CHECK-LABEL: @memmove_variable_mayalias(
; CHECK: [[REM:%.*]] = and i8 %len, 15
; CHECK: [[END:%.*]] = sub i8 %len, [[REM]]
; CHECK: icmp ult ptr addrspace(3) %src,
;
; Backward residual loop (one byte per iteration).
; CHECK: memmove_bwd_residual_loop:
; CHECK: [[BWD_TAIL:%.*]] = phi i8 {{.*}}[ %len,
; CHECK: [[BWD_OFFSET:%.*]] = sub i8 [[BWD_TAIL]], 1
; CHECK: [[SRC_IDX:%.*]] = sext i8 [[BWD_OFFSET]] to i32
; CHECK: getelementptr inbounds i8, ptr addrspace(3) %src, i32 [[SRC_IDX]]
; CHECK: [[DST_IDX:%.*]] = sext i8 [[BWD_OFFSET]] to i64
; CHECK: getelementptr inbounds i8, ptr %dst, i64 [[DST_IDX]]
;
; Backward main loop (16 bytes per iteration).
; CHECK: memmove_bwd_main_loop:
; CHECK: [[BWD_IV:%.*]] = phi i8 {{.*}}[ [[END]],
; CHECK: [[BWD_INDEX:%.*]] = sub i8 [[BWD_IV]], 16
; CHECK: [[SRC_IDX:%.*]] = sext i8 [[BWD_INDEX]] to i32
; CHECK: getelementptr inbounds i8, ptr addrspace(3) %src, i32 [[SRC_IDX]]
; CHECK: [[DST_IDX:%.*]] = sext i8 [[BWD_INDEX]] to i64
; CHECK: getelementptr inbounds i8, ptr %dst, i64 [[DST_IDX]]
;
; Forward main loop (16 bytes per iteration).
; CHECK: memmove_fwd_main_loop:
; CHECK: [[FWD_IV:%.*]] = phi i8
; CHECK: [[SRC_IDX:%.*]] = sext i8 [[FWD_IV]] to i32
; CHECK: getelementptr inbounds i8, ptr addrspace(3) %src, i32 [[SRC_IDX]]
; CHECK: [[DST_IDX:%.*]] = sext i8 [[FWD_IV]] to i64
; CHECK: getelementptr inbounds i8, ptr %dst, i64 [[DST_IDX]]
; CHECK: [[NEXT:%.*]] = add i8 [[FWD_IV]], 16
; CHECK: icmp eq i8 [[NEXT]], [[END]]
;
; Forward residual loop (one byte per iteration).
; CHECK: memmove_fwd_residual_loop:
; CHECK: [[FWD_TAIL:%.*]] = phi i8 {{.*}}[ [[END]],
; CHECK: [[SRC_IDX:%.*]] = sext i8 [[FWD_TAIL]] to i32
; CHECK: getelementptr inbounds i8, ptr addrspace(3) %src, i32 [[SRC_IDX]]
; CHECK: [[DST_IDX:%.*]] = sext i8 [[FWD_TAIL]] to i64
; CHECK: getelementptr inbounds i8, ptr %dst, i64 [[DST_IDX]]
  call void @llvm.memmove.p0.p3.i8(ptr %dst, ptr addrspace(3) %src, i8 %len, i1 false)
  ret void
}
