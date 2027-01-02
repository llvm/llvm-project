// RUN: mlir-opt --verify-roundtrip %s -o /dev/null
// RUN: mlir-translate --mlir-to-llvmir %s | FileCheck %s
// RUN: %if has_llc_binary && nvptx-registered-target %{ mlir-translate --mlir-to-llvmir %s | %llc-verify -march=nvptx64 -mcpu=sm_107f -mattr=+ptx94 %}

llvm.func @applypriority_async_bulk(%ptr : !llvm.ptr<1>, %size : i32) {
  // CHECK-LABEL: define void @applypriority_async_bulk(
  // CHECK-SAME: ptr addrspace(1) %[[PTR:[0-9]+]], i32 %[[SIZE:[0-9]+]]) {
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.evict.priority(ptr addrspace(1) %[[PTR]], i32 %[[SIZE]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.evict.priority(ptr addrspace(1) %[[PTR]], i32 %[[SIZE]], /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.evict.priority(ptr addrspace(1) %[[PTR]], i32 64, /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: call void @llvm.nvvm.applypriority.async.bulk.evict.priority(ptr addrspace(1) %[[PTR]], i32 64, /* evict_policy=L2::evict_normal */ i32 0)
  // CHECK-NEXT: ret void
  // CHECK-NEXT: }
  nvvm.applypriority.async.bulk %ptr, %size
  nvvm.applypriority.async.bulk %ptr, %size evict_priority = evict_normal

  %c64 = llvm.mlir.constant(64 : i32) : i32
  nvvm.applypriority.async.bulk %ptr, %c64
  nvvm.applypriority.async.bulk %ptr, %c64 evict_priority = evict_normal
  llvm.return
}
