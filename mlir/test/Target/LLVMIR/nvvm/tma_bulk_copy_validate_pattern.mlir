// RUN: mlir-opt --verify-roundtrip %s -o /dev/null
// RUN: mlir-translate -mlir-to-llvmir %s | FileCheck %s
// RUN: %if has_llc_binary && nvptx-registered-target %{ mlir-translate --mlir-to-llvmir %s | %llc-verify -march=nvptx64 -mcpu=sm_107f -mattr=+ptx94 %}

//===----------------------------------------------------------------------===//
// shared::cluster (AS7) destination
//===----------------------------------------------------------------------===//

// CHECK-LABEL: define void @tma_bulk_cluster_validate_pattern
// CHECK-SAME: (ptr addrspace(7) %[[DST:[0-9]+]], ptr addrspace(1) %[[SRC:[0-9]+]], ptr addrspace(3) %[[MBAR:[0-9]+]], i32 %[[SIZE:[0-9]+]]) {
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.global.to.shared.cluster.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[MBAR]], ptr addrspace(1) %[[SRC]], i32 %[[SIZE]], i16 0, i64 0, i1 false, i1 false, /* flag_valid_pattern=disabled */ i32 0)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.global.to.shared.cluster.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[MBAR]], ptr addrspace(1) %[[SRC]], i32 %[[SIZE]], i16 0, i64 0, i1 false, i1 false, /* flag_valid_pattern=disabled */ i32 0)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.global.to.shared.cluster.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[MBAR]], ptr addrspace(1) %[[SRC]], i32 %[[SIZE]], i16 0, i64 0, i1 false, i1 false, /* flag_valid_pattern=per_16bytes::80000000 */ i32 1)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.global.to.shared.cluster.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[MBAR]], ptr addrspace(1) %[[SRC]], i32 %[[SIZE]], i16 0, i64 0, i1 false, i1 false, /* flag_valid_pattern=per_16bytes::8000 */ i32 2)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.global.to.shared.cluster.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[MBAR]], ptr addrspace(1) %[[SRC]], i32 %[[SIZE]], i16 0, i64 0, i1 false, i1 false, /* flag_valid_pattern=per_16bytes::80 */ i32 3)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.global.to.shared.cluster.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[MBAR]], ptr addrspace(1) %[[SRC]], i32 %[[SIZE]], i16 0, i64 0, i1 false, i1 false, /* flag_valid_pattern=per_16bytes::8 */ i32 4)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.global.to.shared.cluster.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[MBAR]], ptr addrspace(1) %[[SRC]], i32 %[[SIZE]], i16 0, i64 0, i1 false, i1 false, /* flag_valid_pattern=per_element::ff */ i32 5)
// CHECK-NEXT: ret void
// CHECK-NEXT: }
llvm.func @tma_bulk_cluster_validate_pattern(%dst : !llvm.ptr<7>, %src : !llvm.ptr<1>, %mbar : !llvm.ptr<3>, %size : i32) {
  nvvm.cp.async.bulk.shared.cluster.global %dst, %src, %mbar, %size : !llvm.ptr<7>, !llvm.ptr<1>
  nvvm.cp.async.bulk.shared.cluster.global %dst, %src, %mbar, %size validate_pattern = none : !llvm.ptr<7>, !llvm.ptr<1>
  nvvm.cp.async.bulk.shared.cluster.global %dst, %src, %mbar, %size validate_pattern = per_16bytes_80000000 : !llvm.ptr<7>, !llvm.ptr<1>
  nvvm.cp.async.bulk.shared.cluster.global %dst, %src, %mbar, %size validate_pattern = per_16bytes_8000 : !llvm.ptr<7>, !llvm.ptr<1>
  nvvm.cp.async.bulk.shared.cluster.global %dst, %src, %mbar, %size validate_pattern = per_16bytes_80 : !llvm.ptr<7>, !llvm.ptr<1>
  nvvm.cp.async.bulk.shared.cluster.global %dst, %src, %mbar, %size validate_pattern = per_16bytes_8 : !llvm.ptr<7>, !llvm.ptr<1>
  nvvm.cp.async.bulk.shared.cluster.global %dst, %src, %mbar, %size validate_pattern = per_element_ff : !llvm.ptr<7>, !llvm.ptr<1>
  llvm.return
}

// CHECK-LABEL: define void @tma_bulk_cluster_validate_pattern_hints
// CHECK-SAME: (ptr addrspace(7) %[[DST:[0-9]+]], ptr addrspace(1) %[[SRC:[0-9]+]], ptr addrspace(3) %[[MBAR:[0-9]+]], i32 %[[SIZE:[0-9]+]], i16 %[[MC:[0-9]+]], i64 %[[CH:[0-9]+]]) {
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.global.to.shared.cluster.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[MBAR]], ptr addrspace(1) %[[SRC]], i32 %[[SIZE]], i16 0, i64 0, i1 false, i1 false, /* flag_valid_pattern=per_16bytes::8000 */ i32 2)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.global.to.shared.cluster.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[MBAR]], ptr addrspace(1) %[[SRC]], i32 %[[SIZE]], i16 0, i64 %[[CH]], i1 false, i1 true, /* flag_valid_pattern=per_16bytes::8000 */ i32 2)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.global.to.shared.cluster.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[MBAR]], ptr addrspace(1) %[[SRC]], i32 %[[SIZE]], i16 %[[MC]], i64 0, i1 true, i1 false, /* flag_valid_pattern=per_16bytes::8000 */ i32 2)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.global.to.shared.cluster.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[MBAR]], ptr addrspace(1) %[[SRC]], i32 %[[SIZE]], i16 %[[MC]], i64 %[[CH]], i1 true, i1 true, /* flag_valid_pattern=per_16bytes::8000 */ i32 2)
// CHECK-NEXT: ret void
// CHECK-NEXT: }
llvm.func @tma_bulk_cluster_validate_pattern_hints(%dst : !llvm.ptr<7>, %src : !llvm.ptr<1>, %mbar : !llvm.ptr<3>, %size : i32, %mc : i16, %ch : i64) {
  nvvm.cp.async.bulk.shared.cluster.global %dst, %src, %mbar, %size validate_pattern = per_16bytes_8000 : !llvm.ptr<7>, !llvm.ptr<1>
  nvvm.cp.async.bulk.shared.cluster.global %dst, %src, %mbar, %size l2_cache_hint = %ch validate_pattern = per_16bytes_8000 : !llvm.ptr<7>, !llvm.ptr<1>
  nvvm.cp.async.bulk.shared.cluster.global %dst, %src, %mbar, %size multicast_mask = %mc validate_pattern = per_16bytes_8000 : !llvm.ptr<7>, !llvm.ptr<1>, i16
  nvvm.cp.async.bulk.shared.cluster.global %dst, %src, %mbar, %size multicast_mask = %mc l2_cache_hint = %ch validate_pattern = per_16bytes_8000 : !llvm.ptr<7>, !llvm.ptr<1>, i16
  llvm.return
}

//===----------------------------------------------------------------------===//
// shared::cta (AS3) destination
//===----------------------------------------------------------------------===//

// CHECK-LABEL: define void @tma_bulk_cta_validate_pattern
// CHECK-SAME: (ptr addrspace(3) %[[DST:[0-9]+]], ptr addrspace(1) %[[SRC:[0-9]+]], ptr addrspace(3) %[[MBAR:[0-9]+]], i32 %[[SIZE:[0-9]+]]) {
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.global.to.shared.cta(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[MBAR]], ptr addrspace(1) %[[SRC]], i32 %[[SIZE]], i32 0, i32 0, i64 0, i1 false, i1 false, /* flag_valid_pattern=disabled */ i32 0)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.global.to.shared.cta(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[MBAR]], ptr addrspace(1) %[[SRC]], i32 %[[SIZE]], i32 0, i32 0, i64 0, i1 false, i1 false, /* flag_valid_pattern=disabled */ i32 0)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.global.to.shared.cta(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[MBAR]], ptr addrspace(1) %[[SRC]], i32 %[[SIZE]], i32 0, i32 0, i64 0, i1 false, i1 false, /* flag_valid_pattern=per_16bytes::80000000 */ i32 1)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.global.to.shared.cta(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[MBAR]], ptr addrspace(1) %[[SRC]], i32 %[[SIZE]], i32 0, i32 0, i64 0, i1 false, i1 false, /* flag_valid_pattern=per_16bytes::8000 */ i32 2)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.global.to.shared.cta(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[MBAR]], ptr addrspace(1) %[[SRC]], i32 %[[SIZE]], i32 0, i32 0, i64 0, i1 false, i1 false, /* flag_valid_pattern=per_16bytes::80 */ i32 3)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.global.to.shared.cta(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[MBAR]], ptr addrspace(1) %[[SRC]], i32 %[[SIZE]], i32 0, i32 0, i64 0, i1 false, i1 false, /* flag_valid_pattern=per_16bytes::8 */ i32 4)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.global.to.shared.cta(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[MBAR]], ptr addrspace(1) %[[SRC]], i32 %[[SIZE]], i32 0, i32 0, i64 0, i1 false, i1 false, /* flag_valid_pattern=per_element::ff */ i32 5)
// CHECK-NEXT: ret void
// CHECK-NEXT: }
llvm.func @tma_bulk_cta_validate_pattern(%dst : !llvm.ptr<3>, %src : !llvm.ptr<1>, %mbar : !llvm.ptr<3>, %size : i32) {
  nvvm.cp.async.bulk.shared.cluster.global %dst, %src, %mbar, %size : !llvm.ptr<3>, !llvm.ptr<1>
  nvvm.cp.async.bulk.shared.cluster.global %dst, %src, %mbar, %size validate_pattern = none : !llvm.ptr<3>, !llvm.ptr<1>
  nvvm.cp.async.bulk.shared.cluster.global %dst, %src, %mbar, %size validate_pattern = per_16bytes_80000000 : !llvm.ptr<3>, !llvm.ptr<1>
  nvvm.cp.async.bulk.shared.cluster.global %dst, %src, %mbar, %size validate_pattern = per_16bytes_8000 : !llvm.ptr<3>, !llvm.ptr<1>
  nvvm.cp.async.bulk.shared.cluster.global %dst, %src, %mbar, %size validate_pattern = per_16bytes_80 : !llvm.ptr<3>, !llvm.ptr<1>
  nvvm.cp.async.bulk.shared.cluster.global %dst, %src, %mbar, %size validate_pattern = per_16bytes_8 : !llvm.ptr<3>, !llvm.ptr<1>
  nvvm.cp.async.bulk.shared.cluster.global %dst, %src, %mbar, %size validate_pattern = per_element_ff : !llvm.ptr<3>, !llvm.ptr<1>
  llvm.return
}

// CHECK-LABEL: define void @tma_bulk_cta_validate_pattern_cache
// CHECK-SAME: (ptr addrspace(3) %[[DST:[0-9]+]], ptr addrspace(1) %[[SRC:[0-9]+]], ptr addrspace(3) %[[MBAR:[0-9]+]], i32 %[[SIZE:[0-9]+]], i64 %[[CH:[0-9]+]]) {
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.global.to.shared.cta(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[MBAR]], ptr addrspace(1) %[[SRC]], i32 %[[SIZE]], i32 0, i32 0, i64 0, i1 false, i1 false, /* flag_valid_pattern=per_16bytes::80 */ i32 3)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.global.to.shared.cta(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[MBAR]], ptr addrspace(1) %[[SRC]], i32 %[[SIZE]], i32 0, i32 0, i64 %[[CH]], i1 true, i1 false, /* flag_valid_pattern=per_16bytes::80 */ i32 3)
// CHECK-NEXT: ret void
// CHECK-NEXT: }
llvm.func @tma_bulk_cta_validate_pattern_cache(%dst : !llvm.ptr<3>, %src : !llvm.ptr<1>, %mbar : !llvm.ptr<3>, %size : i32, %ch : i64) {
  nvvm.cp.async.bulk.shared.cluster.global %dst, %src, %mbar, %size validate_pattern = per_16bytes_80 : !llvm.ptr<3>, !llvm.ptr<1>
  nvvm.cp.async.bulk.shared.cluster.global %dst, %src, %mbar, %size l2_cache_hint = %ch validate_pattern = per_16bytes_80 : !llvm.ptr<3>, !llvm.ptr<1>
  llvm.return
}
