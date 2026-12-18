; RUN: opt -passes=early-cse -S < %s | FileCheck %s --check-prefix=CSE
; RUN: opt -passes=loop-deletion -S < %s | FileCheck %s --check-prefix=LOOP

declare i32 @llvm.amdgcn.global.load.monitor.b32.i32(ptr addrspace(1), i32, metadata)
declare i32 @llvm.amdgcn.flat.load.monitor.b32.i32(ptr, i32, metadata)
declare void @llvm.amdgcn.s.monitor.sleep(i16)

define void @poll(ptr addrspace(1) %ptr, ptr addrspace(1) %out) mustprogress {
; LOOP-LABEL: define void @poll(
; LOOP: br label %exit
; LOOP: store i32 1, ptr addrspace(1) %out
; LOOP-NEXT: ret void
entry:
  br label %poll.loop

poll.loop:
  %value = call i32 @llvm.amdgcn.global.load.monitor.b32.i32(ptr addrspace(1) %ptr, i32 0, metadata !0)
  %is.zero = icmp eq i32 %value, 0
  br i1 %is.zero, label %poll.loop, label %exit

exit:
  store i32 1, ptr addrspace(1) %out, align 4
  ret void
}

define i32 @repeated_acquire(ptr addrspace(1) %ptr) {
; CSE-LABEL: define i32 @repeated_acquire(
; CSE: [[FIRST:%.*]] = call i32 @llvm.amdgcn.global.load.monitor.b32.i32(
; CSE-NEXT: %sum = add i32 [[FIRST]], [[FIRST]]
  %first = call i32 @llvm.amdgcn.global.load.monitor.b32.i32(ptr addrspace(1) %ptr, i32 2, metadata !0)
  %second = call i32 @llvm.amdgcn.global.load.monitor.b32.i32(ptr addrspace(1) %ptr, i32 2, metadata !0)
  %sum = add i32 %first, %second
  ret i32 %sum
}

define void @monitor_then_sleep(ptr %ptr) {
; CSE-LABEL: define void @monitor_then_sleep(
; CSE-NOT: call i32 @llvm.amdgcn.flat.load.monitor.b32.i32(
; CSE: call void @llvm.amdgcn.s.monitor.sleep(
  call i32 @llvm.amdgcn.flat.load.monitor.b32.i32(ptr %ptr, i32 0, metadata !0)
  call void @llvm.amdgcn.s.monitor.sleep(i16 10)
  ret void
}

!0 = !{!"agent-one-as"}
