// RUN: mlir-translate -mlir-to-llvmir %s | FileCheck %s

llvm.func @mbarrier_try_wait_state(%barrier: !llvm.ptr, %state : i64) {
  // CHECK-LABEL: define void @mbarrier_try_wait_state(ptr %0, i64 %1) {
  // CHECK-NEXT: %3 = addrspacecast ptr %0 to ptr addrspace(3)
  // CHECK-NEXT: %4 = call i1 @llvm.nvvm.mbarrier.try.wait.scope.cta.space.cta(ptr addrspace(3) %3, i64 %1)
  // CHECK-NEXT: %5 = addrspacecast ptr %0 to ptr addrspace(3)
  // CHECK-NEXT: %6 = call i1 @llvm.nvvm.mbarrier.try.wait.scope.cluster.space.cta(ptr addrspace(3) %5, i64 %1)
  // CHECK-NEXT: %7 = addrspacecast ptr %0 to ptr addrspace(3)
  // CHECK-NEXT: %8 = call i1 @llvm.nvvm.mbarrier.try.wait.relaxed.scope.cta.space.cta(ptr addrspace(3) %7, i64 %1)
  // CHECK-NEXT: %9 = addrspacecast ptr %0 to ptr addrspace(3)
  // CHECK-NEXT: %10 = call i1 @llvm.nvvm.mbarrier.try.wait.relaxed.scope.cluster.space.cta(ptr addrspace(3) %9, i64 %1)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  %0 = nvvm.mbarrier.try_wait %barrier, %state : !llvm.ptr, i64 -> i1
  %1 = nvvm.mbarrier.try_wait %barrier, %state  scope = cluster : !llvm.ptr, i64 -> i1

  %2 = nvvm.mbarrier.try_wait %barrier, %state  relaxed = true : !llvm.ptr, i64 -> i1
  %3 = nvvm.mbarrier.try_wait %barrier, %state  scope = cluster relaxed = true : !llvm.ptr, i64 -> i1

  llvm.return
}

llvm.func @mbarrier_try_wait_state_with_timelimit(%barrier: !llvm.ptr, %state : i64, %ticks : i32) {
  // CHECK-LABEL: define void @mbarrier_try_wait_state_with_timelimit(ptr %0, i64 %1, i32 %2) {
  // CHECK-NEXT: %4 = addrspacecast ptr %0 to ptr addrspace(3)
  // CHECK-NEXT: %5 = call i1 @llvm.nvvm.mbarrier.try.wait.tl.scope.cta.space.cta(ptr addrspace(3) %4, i64 %1, i32 %2)
  // CHECK-NEXT: %6 = addrspacecast ptr %0 to ptr addrspace(3)
  // CHECK-NEXT: %7 = call i1 @llvm.nvvm.mbarrier.try.wait.tl.scope.cluster.space.cta(ptr addrspace(3) %6, i64 %1, i32 %2)
  // CHECK-NEXT: %8 = addrspacecast ptr %0 to ptr addrspace(3)
  // CHECK-NEXT: %9 = call i1 @llvm.nvvm.mbarrier.try.wait.tl.relaxed.scope.cta.space.cta(ptr addrspace(3) %8, i64 %1, i32 %2)
  // CHECK-NEXT: %10 = addrspacecast ptr %0 to ptr addrspace(3)
  // CHECK-NEXT: %11 = call i1 @llvm.nvvm.mbarrier.try.wait.tl.relaxed.scope.cluster.space.cta(ptr addrspace(3) %10, i64 %1, i32 %2)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  %0 = nvvm.mbarrier.try_wait %barrier, %state, %ticks : !llvm.ptr, i64, i32 -> i1
  %1 = nvvm.mbarrier.try_wait %barrier, %state, %ticks  scope = cluster : !llvm.ptr, i64, i32 -> i1

  %2 = nvvm.mbarrier.try_wait %barrier, %state, %ticks  relaxed = true : !llvm.ptr, i64, i32 -> i1
  %3 = nvvm.mbarrier.try_wait %barrier, %state, %ticks  scope = cluster relaxed = true : !llvm.ptr, i64, i32 -> i1

  llvm.return
}

llvm.func @mbarrier_try_wait_shared_state(%barrier: !llvm.ptr<3>, %state : i64) {
  // CHECK-LABEL: define void @mbarrier_try_wait_shared_state(ptr addrspace(3) %0, i64 %1) {
  // CHECK-NEXT: %3 = call i1 @llvm.nvvm.mbarrier.try.wait.scope.cta.space.cta(ptr addrspace(3) %0, i64 %1)
  // CHECK-NEXT: %4 = call i1 @llvm.nvvm.mbarrier.try.wait.scope.cluster.space.cta(ptr addrspace(3) %0, i64 %1)
  // CHECK-NEXT: %5 = call i1 @llvm.nvvm.mbarrier.try.wait.relaxed.scope.cta.space.cta(ptr addrspace(3) %0, i64 %1)
  // CHECK-NEXT: %6 = call i1 @llvm.nvvm.mbarrier.try.wait.relaxed.scope.cluster.space.cta(ptr addrspace(3) %0, i64 %1)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  %0 = nvvm.mbarrier.try_wait %barrier, %state : !llvm.ptr<3>, i64 -> i1
  %1 = nvvm.mbarrier.try_wait %barrier, %state  scope = cluster : !llvm.ptr<3>, i64 -> i1

  %2 = nvvm.mbarrier.try_wait %barrier, %state  relaxed = true : !llvm.ptr<3>, i64 -> i1
  %3 = nvvm.mbarrier.try_wait %barrier, %state  scope = cluster relaxed = true : !llvm.ptr<3>, i64 -> i1
  llvm.return
}

llvm.func @mbarrier_try_wait_shared_state_with_timelimit(%barrier: !llvm.ptr<3>, %state : i64, %ticks : i32) {
  // CHECK-LABEL: define void @mbarrier_try_wait_shared_state_with_timelimit(ptr addrspace(3) %0, i64 %1, i32 %2) {
  // CHECK-NEXT: %4 = call i1 @llvm.nvvm.mbarrier.try.wait.tl.scope.cta.space.cta(ptr addrspace(3) %0, i64 %1, i32 %2)
  // CHECK-NEXT: %5 = call i1 @llvm.nvvm.mbarrier.try.wait.tl.scope.cluster.space.cta(ptr addrspace(3) %0, i64 %1, i32 %2)
  // CHECK-NEXT: %6 = call i1 @llvm.nvvm.mbarrier.try.wait.tl.relaxed.scope.cta.space.cta(ptr addrspace(3) %0, i64 %1, i32 %2)
  // CHECK-NEXT: %7 = call i1 @llvm.nvvm.mbarrier.try.wait.tl.relaxed.scope.cluster.space.cta(ptr addrspace(3) %0, i64 %1, i32 %2)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  %0 = nvvm.mbarrier.try_wait %barrier, %state, %ticks : !llvm.ptr<3>, i64, i32 -> i1
  %1 = nvvm.mbarrier.try_wait %barrier, %state, %ticks  scope = cluster : !llvm.ptr<3>, i64, i32 -> i1

  %2 = nvvm.mbarrier.try_wait %barrier, %state, %ticks  relaxed = true : !llvm.ptr<3>, i64, i32 -> i1
  %3 = nvvm.mbarrier.try_wait %barrier, %state, %ticks  scope = cluster relaxed = true : !llvm.ptr<3>, i64, i32 -> i1
  llvm.return
}

llvm.func @mbarrier_try_wait_phase(%barrier: !llvm.ptr, %phase : i32) {
  // CHECK-LABEL: define void @mbarrier_try_wait_phase(ptr %0, i32 %1) {
  // CHECK-NEXT: %3 = addrspacecast ptr %0 to ptr addrspace(3)
  // CHECK-NEXT: %4 = call i1 @llvm.nvvm.mbarrier.try.wait.parity.scope.cta.space.cta(ptr addrspace(3) %3, i32 %1)
  // CHECK-NEXT: %5 = addrspacecast ptr %0 to ptr addrspace(3)
  // CHECK-NEXT: %6 = call i1 @llvm.nvvm.mbarrier.try.wait.parity.scope.cluster.space.cta(ptr addrspace(3) %5, i32 %1)
  // CHECK-NEXT: %7 = addrspacecast ptr %0 to ptr addrspace(3)
  // CHECK-NEXT: %8 = call i1 @llvm.nvvm.mbarrier.try.wait.parity.relaxed.scope.cta.space.cta(ptr addrspace(3) %7, i32 %1)
  // CHECK-NEXT: %9 = addrspacecast ptr %0 to ptr addrspace(3)
  // CHECK-NEXT: %10 = call i1 @llvm.nvvm.mbarrier.try.wait.parity.relaxed.scope.cluster.space.cta(ptr addrspace(3) %9, i32 %1)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  %0 = nvvm.mbarrier.try_wait %barrier, %phase : !llvm.ptr, i32 -> i1
  %1 = nvvm.mbarrier.try_wait %barrier, %phase  scope = cluster : !llvm.ptr, i32 -> i1

  %2 = nvvm.mbarrier.try_wait %barrier, %phase  relaxed = true : !llvm.ptr, i32 -> i1
  %3 = nvvm.mbarrier.try_wait %barrier, %phase  scope = cluster relaxed = true : !llvm.ptr, i32 -> i1
  llvm.return
}

llvm.func @mbarrier_try_wait_phase_with_timelimit(%barrier: !llvm.ptr, %phase : i32, %ticks : i32) {
  // CHECK-LABEL: define void @mbarrier_try_wait_phase_with_timelimit(ptr %0, i32 %1, i32 %2) {
  // CHECK-NEXT: %4 = addrspacecast ptr %0 to ptr addrspace(3)
  // CHECK-NEXT: %5 = call i1 @llvm.nvvm.mbarrier.try.wait.parity.tl.scope.cta.space.cta(ptr addrspace(3) %4, i32 %1, i32 %2)
  // CHECK-NEXT: %6 = addrspacecast ptr %0 to ptr addrspace(3)
  // CHECK-NEXT: %7 = call i1 @llvm.nvvm.mbarrier.try.wait.parity.tl.scope.cluster.space.cta(ptr addrspace(3) %6, i32 %1, i32 %2)
  // CHECK-NEXT: %8 = addrspacecast ptr %0 to ptr addrspace(3)
  // CHECK-NEXT: %9 = call i1 @llvm.nvvm.mbarrier.try.wait.parity.tl.relaxed.scope.cta.space.cta(ptr addrspace(3) %8, i32 %1, i32 %2)
  // CHECK-NEXT: %10 = addrspacecast ptr %0 to ptr addrspace(3)
  // CHECK-NEXT: %11 = call i1 @llvm.nvvm.mbarrier.try.wait.parity.tl.relaxed.scope.cluster.space.cta(ptr addrspace(3) %10, i32 %1, i32 %2)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  %0 = nvvm.mbarrier.try_wait %barrier, %phase, %ticks : !llvm.ptr, i32, i32 -> i1
  %1 = nvvm.mbarrier.try_wait %barrier, %phase, %ticks  scope = cluster : !llvm.ptr, i32, i32 -> i1

  %2 = nvvm.mbarrier.try_wait %barrier, %phase, %ticks  relaxed = true : !llvm.ptr, i32, i32 -> i1
  %3 = nvvm.mbarrier.try_wait %barrier, %phase, %ticks  scope = cluster relaxed = true : !llvm.ptr, i32, i32 -> i1
  llvm.return
}

llvm.func @mbarrier_try_wait_shared_phase(%barrier: !llvm.ptr<3>, %phase : i32) {
  // CHECK-LABEL: define void @mbarrier_try_wait_shared_phase(ptr addrspace(3) %0, i32 %1) {
  // CHECK-NEXT: %3 = call i1 @llvm.nvvm.mbarrier.try.wait.parity.scope.cta.space.cta(ptr addrspace(3) %0, i32 %1)
  // CHECK-NEXT: %4 = call i1 @llvm.nvvm.mbarrier.try.wait.parity.scope.cluster.space.cta(ptr addrspace(3) %0, i32 %1)
  // CHECK-NEXT: %5 = call i1 @llvm.nvvm.mbarrier.try.wait.parity.relaxed.scope.cta.space.cta(ptr addrspace(3) %0, i32 %1)
  // CHECK-NEXT: %6 = call i1 @llvm.nvvm.mbarrier.try.wait.parity.relaxed.scope.cluster.space.cta(ptr addrspace(3) %0, i32 %1)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  %0 = nvvm.mbarrier.try_wait %barrier, %phase : !llvm.ptr<3>, i32 -> i1
  %1 = nvvm.mbarrier.try_wait %barrier, %phase  scope = cluster : !llvm.ptr<3>, i32 -> i1

  %2 = nvvm.mbarrier.try_wait %barrier, %phase  relaxed = true : !llvm.ptr<3>, i32 -> i1
  %3 = nvvm.mbarrier.try_wait %barrier, %phase  scope = cluster relaxed = true : !llvm.ptr<3>, i32 -> i1
  llvm.return
}

llvm.func @mbarrier_try_wait_shared_phase_with_timelimit(%barrier: !llvm.ptr<3>, %phase : i32, %ticks : i32) {
  // CHECK-LABEL: define void @mbarrier_try_wait_shared_phase_with_timelimit(ptr addrspace(3) %0, i32 %1, i32 %2) {
  // CHECK-NEXT: %4 = call i1 @llvm.nvvm.mbarrier.try.wait.parity.tl.scope.cta.space.cta(ptr addrspace(3) %0, i32 %1, i32 %2)
  // CHECK-NEXT: %5 = call i1 @llvm.nvvm.mbarrier.try.wait.parity.tl.scope.cluster.space.cta(ptr addrspace(3) %0, i32 %1, i32 %2)
  // CHECK-NEXT: %6 = call i1 @llvm.nvvm.mbarrier.try.wait.parity.tl.relaxed.scope.cta.space.cta(ptr addrspace(3) %0, i32 %1, i32 %2)
  // CHECK-NEXT: %7 = call i1 @llvm.nvvm.mbarrier.try.wait.parity.tl.relaxed.scope.cluster.space.cta(ptr addrspace(3) %0, i32 %1, i32 %2)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  %0 = nvvm.mbarrier.try_wait %barrier, %phase, %ticks : !llvm.ptr<3>, i32, i32 -> i1
  %1 = nvvm.mbarrier.try_wait %barrier, %phase, %ticks  scope = cluster : !llvm.ptr<3>, i32, i32 -> i1

  %2 = nvvm.mbarrier.try_wait %barrier, %phase, %ticks  relaxed = true : !llvm.ptr<3>, i32, i32 -> i1
  %3 = nvvm.mbarrier.try_wait %barrier, %phase, %ticks  scope = cluster relaxed = true : !llvm.ptr<3>, i32, i32 -> i1
  llvm.return
}

llvm.func @mbarrier_try_wait_primary_scalar(%generic: !llvm.ptr, %shared: !llvm.ptr<3>, %state: i64, %phase: i32, %ticks: i32) -> i1 {
  // CHECK-LABEL: define i1 @mbarrier_try_wait_primary_scalar(
  // CHECK-SAME: ptr [[GENERIC:%[0-9]+]], ptr addrspace(3) [[SHARED:%[0-9]+]], i64 [[STATE:%[0-9]+]], i32 [[PARITY:%[0-9]+]], i32 [[TICKS:%[0-9]+]]) {
  // CHECK: [[ADDR:%.*]] = addrspacecast ptr [[GENERIC]] to ptr addrspace(3)
  // CHECK-NEXT: call { i1, i1, i32 } @llvm.nvvm.mbarrier.try.wait.primary.scope.cta.space.cta(ptr addrspace(3) [[ADDR]], i64 [[STATE]])
  // CHECK: call { i1, i1, i32 } @llvm.nvvm.mbarrier.try.wait.primary.relaxed.scope.cluster.space.cta(ptr addrspace(3) [[SHARED]], i64 [[STATE]])
  // CHECK: call { i1, i1, i32 } @llvm.nvvm.mbarrier.try.wait.parity.primary.scope.cta.space.cta(ptr addrspace(3) [[SHARED]], i32 [[PARITY]])
  // CHECK: call { i1, i1, i32 } @llvm.nvvm.mbarrier.try.wait.parity.primary.relaxed.scope.cluster.space.cta(ptr addrspace(3) [[SHARED]], i32 [[PARITY]])
  // CHECK: call { i1, i1, i32 } @llvm.nvvm.mbarrier.try.wait.tl.primary.scope.cta.space.cta(ptr addrspace(3) [[SHARED]], i64 [[STATE]], i32 [[TICKS]])
  // CHECK: call { i1, i1, i32 } @llvm.nvvm.mbarrier.try.wait.tl.primary.relaxed.scope.cluster.space.cta(ptr addrspace(3) [[SHARED]], i64 [[STATE]], i32 [[TICKS]])
  // CHECK: call { i1, i1, i32 } @llvm.nvvm.mbarrier.try.wait.parity.tl.primary.scope.cta.space.cta(ptr addrspace(3) [[SHARED]], i32 [[PARITY]], i32 0)
  // CHECK: [[CALL:%.*]] = call { i1, i1, i32 } @llvm.nvvm.mbarrier.try.wait.parity.tl.primary.relaxed.scope.cluster.space.cta(ptr addrspace(3) [[SHARED]], i32 [[PARITY]], i32 [[TICKS]])
  // CHECK-NEXT: [[READY:%.*]] = extractvalue { i1, i1, i32 } [[CALL]], 0
  // CHECK-NEXT: ret i1 [[READY]]
  // The acquire waits must emit calls even though their results are unused.
  %0 = nvvm.mbarrier.try_wait %generic, %state phase = primary : !llvm.ptr, i64 -> i1
  %1 = nvvm.mbarrier.try_wait %shared, %state scope = cluster relaxed = true phase = primary : !llvm.ptr<3>, i64 -> i1
  %2 = nvvm.mbarrier.try_wait %shared, %phase phase = primary : !llvm.ptr<3>, i32 -> i1
  %3 = nvvm.mbarrier.try_wait %shared, %phase scope = cluster relaxed = true phase = primary : !llvm.ptr<3>, i32 -> i1
  %zero = llvm.mlir.constant(0 : i32) : i32
  %4 = nvvm.mbarrier.try_wait %shared, %state, %ticks phase = primary : !llvm.ptr<3>, i64, i32 -> i1
  %5 = nvvm.mbarrier.try_wait %shared, %state, %ticks scope = cluster relaxed = true phase = primary : !llvm.ptr<3>, i64, i32 -> i1
  %6 = nvvm.mbarrier.try_wait %shared, %phase, %zero phase = primary : !llvm.ptr<3>, i32, i32 -> i1
  %ready = nvvm.mbarrier.try_wait %shared, %phase, %ticks scope = cluster relaxed = true phase = primary : !llvm.ptr<3>, i32, i32 -> i1
  llvm.return %ready : i1
}

llvm.func @mbarrier_try_wait_primary_pair(%shared: !llvm.ptr<3>, %state: i64, %phase: i32, %ticks: i32) -> !llvm.struct<(i1, i1)> {
  // CHECK-LABEL: define { i1, i1 } @mbarrier_try_wait_primary_pair(
  // CHECK-SAME: ptr addrspace(3) [[SHARED:%[0-9]+]], i64 [[STATE:%[0-9]+]], i32 [[PARITY:%[0-9]+]], i32 [[TICKS:%[0-9]+]]) {
  // CHECK: call { i1, i1, i32 } @llvm.nvvm.mbarrier.try.wait.primary.scope.cluster.space.cta(ptr addrspace(3) [[SHARED]], i64 [[STATE]])
  // CHECK: call { i1, i1, i32 } @llvm.nvvm.mbarrier.try.wait.parity.primary.relaxed.scope.cta.space.cta(ptr addrspace(3) [[SHARED]], i32 [[PARITY]])
  // CHECK: call { i1, i1, i32 } @llvm.nvvm.mbarrier.try.wait.parity.tl.primary.relaxed.scope.cta.space.cta(ptr addrspace(3) [[SHARED]], i32 [[PARITY]], i32 [[TICKS]])
  // CHECK: [[CALL:%.*]] = call { i1, i1, i32 } @llvm.nvvm.mbarrier.try.wait.tl.primary.scope.cluster.space.cta(ptr addrspace(3) [[SHARED]], i64 [[STATE]], i32 [[TICKS]])
  // CHECK-NEXT: [[COMPLETE:%.*]] = extractvalue { i1, i1, i32 } [[CALL]], 0
  // CHECK-NEXT: [[PAIR0:%.*]] = insertvalue { i1, i1 } poison, i1 [[COMPLETE]], 0
  // CHECK-NEXT: [[SEEN:%.*]] = extractvalue { i1, i1, i32 } [[CALL]], 1
  // CHECK-NEXT: [[PAIR:%.*]] = insertvalue { i1, i1 } [[PAIR0]], i1 [[SEEN]], 1
  // CHECK-NEXT: ret { i1, i1 } [[PAIR]]
  %0 = nvvm.mbarrier.try_wait %shared, %state scope = cluster phase = primary : !llvm.ptr<3>, i64 -> i1
  %1 = nvvm.mbarrier.try_wait %shared, %phase relaxed = true phase = primary : !llvm.ptr<3>, i32 -> i1
  %2 = nvvm.mbarrier.try_wait %shared, %phase, %ticks relaxed = true phase = primary : !llvm.ptr<3>, i32, i32 -> i1
  %pair = nvvm.mbarrier.try_wait %shared, %state, %ticks scope = cluster phase = primary : !llvm.ptr<3>, i64, i32 -> !llvm.struct<(i1, i1)>
  llvm.return %pair : !llvm.struct<(i1, i1)>
}

llvm.func @mbarrier_try_wait_primary_full(%generic: !llvm.ptr, %shared: !llvm.ptr<3>, %state: i64, %phase: i32, %ticks: i32) -> !llvm.struct<(i1, i1, i32)> {
  // CHECK-LABEL: define { i1, i1, i32 } @mbarrier_try_wait_primary_full(
  // CHECK-SAME: ptr [[GENERIC:%[0-9]+]], ptr addrspace(3) [[SHARED:%[0-9]+]], i64 [[STATE:%[0-9]+]], i32 [[PARITY:%[0-9]+]], i32 [[TICKS:%[0-9]+]]) {
  // CHECK: call { i1, i1, i32 } @llvm.nvvm.mbarrier.try.wait.parity.primary.scope.cluster.space.cta(ptr addrspace(3) [[SHARED]], i32 [[PARITY]])
  // CHECK: call { i1, i1, i32 } @llvm.nvvm.mbarrier.try.wait.primary.relaxed.scope.cta.space.cta(ptr addrspace(3) [[SHARED]], i64 [[STATE]])
  // CHECK: call { i1, i1, i32 } @llvm.nvvm.mbarrier.try.wait.parity.tl.primary.scope.cluster.space.cta(ptr addrspace(3) [[SHARED]], i32 [[PARITY]], i32 [[TICKS]])
  // CHECK: [[ADDR:%.*]] = addrspacecast ptr [[GENERIC]] to ptr addrspace(3)
  // CHECK-NEXT: [[FULL:%.*]] = call { i1, i1, i32 } @llvm.nvvm.mbarrier.try.wait.tl.primary.relaxed.scope.cta.space.cta(ptr addrspace(3) [[ADDR]], i64 [[STATE]], i32 [[TICKS]])
  // CHECK-NEXT: ret { i1, i1, i32 } [[FULL]]
  %0 = nvvm.mbarrier.try_wait %shared, %phase scope = cluster phase = primary : !llvm.ptr<3>, i32 -> i1
  %1 = nvvm.mbarrier.try_wait %shared, %state relaxed = true phase = primary : !llvm.ptr<3>, i64 -> i1
  %2 = nvvm.mbarrier.try_wait %shared, %phase, %ticks scope = cluster phase = primary : !llvm.ptr<3>, i32, i32 -> i1
  %full = nvvm.mbarrier.try_wait %generic, %state, %ticks relaxed = true phase = primary : !llvm.ptr, i64, i32 -> !llvm.struct<(i1, i1, i32)>
  llvm.return %full : !llvm.struct<(i1, i1, i32)>
}

llvm.func @mbarrier_try_wait_conditional(%generic: !llvm.ptr, %shared: !llvm.ptr<3>, %phase: i32, %ticks: i32) -> i1 {
  // CHECK-LABEL: define i1 @mbarrier_try_wait_conditional(
  // CHECK-SAME: ptr [[GENERIC:%[0-9]+]], ptr addrspace(3) [[SHARED:%[0-9]+]], i32 [[PARITY:%[0-9]+]], i32 [[TICKS:%[0-9]+]]) {
  // CHECK: [[ADDR:%.*]] = addrspacecast ptr [[GENERIC]] to ptr addrspace(3)
  // CHECK-NEXT: call i1 @llvm.nvvm.mbarrier.try.wait.parity.conditional.scope.cta.space.cta(ptr addrspace(3) [[ADDR]], i32 [[PARITY]])
  // CHECK: call i1 @llvm.nvvm.mbarrier.try.wait.parity.conditional.scope.cluster.space.cta(ptr addrspace(3) [[SHARED]], i32 [[PARITY]])
  // CHECK: call i1 @llvm.nvvm.mbarrier.try.wait.parity.conditional.relaxed.scope.cta.space.cta(ptr addrspace(3) [[SHARED]], i32 [[PARITY]])
  // CHECK: call i1 @llvm.nvvm.mbarrier.try.wait.parity.conditional.relaxed.scope.cluster.space.cta(ptr addrspace(3) [[SHARED]], i32 [[PARITY]])
  // CHECK: call i1 @llvm.nvvm.mbarrier.try.wait.parity.tl.conditional.scope.cta.space.cta(ptr addrspace(3) [[SHARED]], i32 [[PARITY]], i32 [[TICKS]])
  // CHECK: call i1 @llvm.nvvm.mbarrier.try.wait.parity.tl.conditional.scope.cluster.space.cta(ptr addrspace(3) [[SHARED]], i32 [[PARITY]], i32 [[TICKS]])
  // CHECK: call i1 @llvm.nvvm.mbarrier.try.wait.parity.tl.conditional.relaxed.scope.cta.space.cta(ptr addrspace(3) [[SHARED]], i32 [[PARITY]], i32 [[TICKS]])
  // CHECK: [[RESULT:%.*]] = call i1 @llvm.nvvm.mbarrier.try.wait.parity.tl.conditional.relaxed.scope.cluster.space.cta(ptr addrspace(3) [[SHARED]], i32 [[PARITY]], i32 [[TICKS]])
  // CHECK-NEXT: ret i1 [[RESULT]]
  %0 = nvvm.mbarrier.try_wait %generic, %phase phase = conditional : !llvm.ptr, i32 -> i1
  %1 = nvvm.mbarrier.try_wait %shared, %phase scope = cluster phase = conditional : !llvm.ptr<3>, i32 -> i1
  %2 = nvvm.mbarrier.try_wait %shared, %phase relaxed = true phase = conditional : !llvm.ptr<3>, i32 -> i1
  %3 = nvvm.mbarrier.try_wait %shared, %phase scope = cluster relaxed = true phase = conditional : !llvm.ptr<3>, i32 -> i1
  %4 = nvvm.mbarrier.try_wait %shared, %phase, %ticks phase = conditional : !llvm.ptr<3>, i32, i32 -> i1
  %5 = nvvm.mbarrier.try_wait %shared, %phase, %ticks scope = cluster phase = conditional : !llvm.ptr<3>, i32, i32 -> i1
  %6 = nvvm.mbarrier.try_wait %shared, %phase, %ticks relaxed = true phase = conditional : !llvm.ptr<3>, i32, i32 -> i1
  %ready = nvvm.mbarrier.try_wait %shared, %phase, %ticks scope = cluster relaxed = true phase = conditional : !llvm.ptr<3>, i32, i32 -> i1
  llvm.return %ready : i1
}
