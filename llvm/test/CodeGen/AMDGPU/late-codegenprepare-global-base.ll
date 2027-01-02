; RUN: opt -S -mtriple=amdgpu9.00-amd-amdhsa -passes=amdgpu-late-codegenprepare,verify < %s | FileCheck %s --check-prefixes=CHECK,UNSIGNED
; RUN: opt -S -mtriple=amdgpu9.00-amd-amdhsa -amdgpu-late-codegenprepare < %s | FileCheck %s --check-prefixes=CHECK,UNSIGNED
; RUN: opt -S -mtriple=amdgpu12.50-amd-amdhsa -passes=amdgpu-late-codegenprepare,verify < %s | FileCheck %s --check-prefixes=CHECK,SIGNED
; RUN: opt -S -mtriple=amdgpu8.03-amd-amdhsa -passes=amdgpu-late-codegenprepare,verify < %s | FileCheck %s --check-prefix=OLD

declare i32 @llvm.amdgcn.workitem.id.x()
declare void @escape(ptr addrspace(1))

; A uniform, loop-carried base and a 32-bit divergent byte offset.
define amdgpu_kernel void @split(ptr addrspace(1) %base, i32 %n) {
; CHECK-LABEL: define amdgpu_kernel void @split(
; CHECK: [[OFFSET:%.*]] = trunc i64 %offset to i32
; CHECK: loop:
; CHECK: %p = phi ptr addrspace(1) [ %base, %entry ], [ %next, %loop ]
; CHECK: [[EXT:%.*]] = {{[sz]ext}} i32 [[OFFSET]] to i64
; CHECK-NEXT: [[ADDR:%.*]] = getelementptr i8, ptr addrspace(1) %p, i64 [[EXT]]
; CHECK-NEXT: store i8 0, ptr addrspace(1) [[ADDR]]
; CHECK: %next = getelementptr i8, ptr addrspace(1) %p, i64 8
; OLD-LABEL: define amdgpu_kernel void @split(
; OLD: %p = phi ptr addrspace(1) [ %start, %entry ], [ %next, %loop ]
entry:
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %offset = zext i32 %id to i64
  %start = getelementptr inbounds i8, ptr addrspace(1) %base, i64 %offset
  br label %loop
loop:
  %p = phi ptr addrspace(1) [ %start, %entry ], [ %next, %loop ]
  %i = phi i32 [ %n, %entry ], [ %dec, %loop ]
  store i8 0, ptr addrspace(1) %p, align 1
  %next = getelementptr inbounds i8, ptr addrspace(1) %p, i64 8
  %dec = add i32 %i, -1
  %done = icmp eq i32 %dec, 0
  br i1 %done, label %exit, label %loop
exit:
  ret void
}

; Do not split for an offset not representable in the hardware's vaddr field.
define amdgpu_kernel void @wide_offset(ptr addrspace(1) %base, i32 %n) {
; CHECK-LABEL: define amdgpu_kernel void @wide_offset(
; CHECK: %p = phi ptr addrspace(1) [ %start, %entry ], [ %next, %loop ]
entry:
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %offset = zext i32 %id to i64
  %wide = shl i64 %offset, 32
  %start = getelementptr i8, ptr addrspace(1) %base, i64 %wide
  br label %loop
loop:
  %p = phi ptr addrspace(1) [ %start, %entry ], [ %next, %loop ]
  %i = phi i32 [ %n, %entry ], [ %dec, %loop ]
  store i8 0, ptr addrspace(1) %p, align 1
  %next = getelementptr i8, ptr addrspace(1) %p, i64 8
  %dec = add i32 %i, -1
  %done = icmp eq i32 %dec, 0
  br i1 %done, label %exit, label %loop
exit:
  ret void
}

; A signed offset is legal only on targets with signed global offsets.
define amdgpu_kernel void @signed_offset(ptr addrspace(1) %base, i32 %n) {
; CHECK-LABEL: define amdgpu_kernel void @signed_offset(
; UNSIGNED: %p = phi ptr addrspace(1) [ %start, %entry ], [ %next, %loop ]
; SIGNED: %p = phi ptr addrspace(1) [ %base, %entry ], [ %next, %loop ]
entry:
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %neg = sub i32 %id, 1024
  %offset = sext i32 %neg to i64
  %start = getelementptr i8, ptr addrspace(1) %base, i64 %offset
  br label %loop
loop:
  %p = phi ptr addrspace(1) [ %start, %entry ], [ %next, %loop ]
  %i = phi i32 [ %n, %entry ], [ %dec, %loop ]
  store i8 0, ptr addrspace(1) %p, align 1
  %next = getelementptr i8, ptr addrspace(1) %p, i64 8
  %dec = add i32 %i, -1
  %done = icmp eq i32 %dec, 0
  br i1 %done, label %exit, label %loop
exit:
  ret void
}

; A divergent exit makes this a non-uniform recurrence.
define amdgpu_kernel void @divergent_exit(ptr addrspace(1) %base) {
; CHECK-LABEL: define amdgpu_kernel void @divergent_exit(
; CHECK: %p = phi ptr addrspace(1) [ %start, %entry ], [ %next, %loop ]
entry:
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %offset = zext i32 %id to i64
  %start = getelementptr i8, ptr addrspace(1) %base, i64 %offset
  br label %loop
loop:
  %p = phi ptr addrspace(1) [ %start, %entry ], [ %next, %loop ]
  %i = phi i32 [ %id, %entry ], [ %dec, %loop ]
  store i8 0, ptr addrspace(1) %p, align 1
  %next = getelementptr i8, ptr addrspace(1) %p, i64 8
  %dec = add i32 %i, -1
  %done = icmp eq i32 %dec, 0
  br i1 %done, label %exit, label %loop
exit:
  ret void
}

; Do not materialize an extra full vector address for non-memory uses.
define amdgpu_kernel void @escaping(ptr addrspace(1) %base, i32 %n) {
; CHECK-LABEL: define amdgpu_kernel void @escaping(
; CHECK: %p = phi ptr addrspace(1) [ %start, %entry ], [ %next, %loop ]
entry:
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %offset = zext i32 %id to i64
  %start = getelementptr i8, ptr addrspace(1) %base, i64 %offset
  br label %loop
loop:
  %p = phi ptr addrspace(1) [ %start, %entry ], [ %next, %loop ]
  %i = phi i32 [ %n, %entry ], [ %dec, %loop ]
  store i8 0, ptr addrspace(1) %p, align 1
  call void @escape(ptr addrspace(1) %p)
  %next = getelementptr i8, ptr addrspace(1) %p, i64 8
  %dec = add i32 %i, -1
  %done = icmp eq i32 %dec, 0
  br i1 %done, label %exit, label %loop
exit:
  ret void
}

; The same split works with a separate latch block and multiple memory uses.
define amdgpu_kernel void @separate_latch(ptr addrspace(1) %base, i32 %n) {
; CHECK-LABEL: define amdgpu_kernel void @separate_latch(
; CHECK: [[OFFSET:%.*]] = trunc i64 %offset to i32
; CHECK: header:
; CHECK: %p = phi ptr addrspace(1) [ %base, %entry ], [ %next, %latch ]
; CHECK: [[EXT1:%.*]] = {{[sz]ext}} i32 [[OFFSET]] to i64
; CHECK-NEXT: [[ADDR1:%.*]] = getelementptr i8, ptr addrspace(1) %p, i64 [[EXT1]]
; CHECK-NEXT: %val = load i8, ptr addrspace(1) [[ADDR1]]
; CHECK: latch:
; CHECK: [[EXT2:%.*]] = {{[sz]ext}} i32 [[OFFSET]] to i64
; CHECK-NEXT: [[ADDR2:%.*]] = getelementptr i8, ptr addrspace(1) %p, i64 [[EXT2]]
; CHECK-NEXT: store i8 %val, ptr addrspace(1) [[ADDR2]]
; CHECK: %next = getelementptr i8, ptr addrspace(1) %p, i64 8
entry:
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %offset = zext i32 %id to i64
  %start = getelementptr i8, ptr addrspace(1) %base, i64 %offset
  br label %header
header:
  %p = phi ptr addrspace(1) [ %start, %entry ], [ %next, %latch ]
  %i = phi i32 [ %n, %entry ], [ %dec, %latch ]
  %val = load i8, ptr addrspace(1) %p, align 1
  br label %latch
latch:
  store i8 %val, ptr addrspace(1) %p, align 1
  %next = getelementptr i8, ptr addrspace(1) %p, i64 8
  %dec = add i32 %i, -1
  %done = icmp eq i32 %dec, 0
  br i1 %done, label %exit, label %header
exit:
  ret void
}

; The induction stride itself is divergent, not just the initial address.
define amdgpu_kernel void @divergent_stride(ptr addrspace(1) %base, i32 %n) {
; CHECK-LABEL: define amdgpu_kernel void @divergent_stride(
; CHECK: %p = phi ptr addrspace(1) [ %start, %entry ], [ %next, %loop ]
entry:
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %offset = zext i32 %id to i64
  %start = getelementptr i8, ptr addrspace(1) %base, i64 %offset
  br label %loop
loop:
  %p = phi ptr addrspace(1) [ %start, %entry ], [ %next, %loop ]
  %i = phi i32 [ %n, %entry ], [ %dec, %loop ]
  store i8 0, ptr addrspace(1) %p, align 1
  %next = getelementptr i8, ptr addrspace(1) %p, i64 %offset
  %dec = add i32 %i, -1
  %done = icmp eq i32 %dec, 0
  br i1 %done, label %exit, label %loop
exit:
  ret void
}

; The same bit pattern may fit an unsigned but not a signed 32-bit offset.
define amdgpu_kernel void @high_unsigned_offset(ptr addrspace(1) %base, i32 %n) {
; CHECK-LABEL: define amdgpu_kernel void @high_unsigned_offset(
; UNSIGNED: %p = phi ptr addrspace(1) [ %base, %entry ], [ %next, %loop ]
; SIGNED: %p = phi ptr addrspace(1) [ %start, %entry ], [ %next, %loop ]
entry:
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %high = or i32 %id, -2147483648
  %offset = zext i32 %high to i64
  %start = getelementptr i8, ptr addrspace(1) %base, i64 %offset
  br label %loop
loop:
  %p = phi ptr addrspace(1) [ %start, %entry ], [ %next, %loop ]
  %i = phi i32 [ %n, %entry ], [ %dec, %loop ]
  store i8 0, ptr addrspace(1) %p, align 1
  %next = getelementptr i8, ptr addrspace(1) %p, i64 8
  %dec = add i32 %i, -1
  %done = icmp eq i32 %dec, 0
  br i1 %done, label %exit, label %loop
exit:
  ret void
}

; A store of the pointer itself is not an address-mode use.
define amdgpu_kernel void @stored_pointer(ptr addrspace(1) %base, ptr addrspace(1) %slot, i32 %n) {
; CHECK-LABEL: define amdgpu_kernel void @stored_pointer(
; CHECK: %p = phi ptr addrspace(1) [ %start, %entry ], [ %next, %loop ]
entry:
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %offset = zext i32 %id to i64
  %start = getelementptr i8, ptr addrspace(1) %base, i64 %offset
  br label %loop
loop:
  %p = phi ptr addrspace(1) [ %start, %entry ], [ %next, %loop ]
  %i = phi i32 [ %n, %entry ], [ %dec, %loop ]
  store ptr addrspace(1) %p, ptr addrspace(1) %slot, align 8
  %next = getelementptr i8, ptr addrspace(1) %p, i64 8
  %dec = add i32 %i, -1
  %done = icmp eq i32 %dec, 0
  br i1 %done, label %exit, label %loop
exit:
  ret void
}

; The exits themselves can be uniform although the path to an exit is not.
define amdgpu_kernel void @divergent_internal_exit(ptr addrspace(1) %base, i32 %n) {
; CHECK-LABEL: define amdgpu_kernel void @divergent_internal_exit(
; CHECK: %p = phi ptr addrspace(1) [ %start, %entry ], [ %next, %latch ]
entry:
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %offset = zext i32 %id to i64
  %start = getelementptr i8, ptr addrspace(1) %base, i64 %offset
  br label %loop
loop:
  %p = phi ptr addrspace(1) [ %start, %entry ], [ %next, %latch ]
  %i = phi i32 [ %n, %entry ], [ %dec, %latch ]
  store i8 0, ptr addrspace(1) %p, align 1
  %early = icmp eq i32 %i, %id
  br i1 %early, label %choose_exit, label %latch
choose_exit:
  %choose = icmp eq i32 %n, 1
  br i1 %choose, label %exit, label %latch
latch:
  %next = getelementptr i8, ptr addrspace(1) %p, i64 8
  %dec = add i32 %i, -1
  %done = icmp eq i32 %dec, 0
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
