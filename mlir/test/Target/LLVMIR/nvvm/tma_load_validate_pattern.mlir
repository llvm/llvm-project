// RUN: mlir-opt --verify-roundtrip %s -o /dev/null
// RUN: mlir-translate -mlir-to-llvmir %s | FileCheck %s
// RUN: %if has_llc_binary && nvptx-registered-target %{ mlir-translate --mlir-to-llvmir %s | %llc-verify -march=nvptx64 -mcpu=sm_107f -mattr=+ptx94 %}

//===----------------------------------------------------------------------===//
// TILE 1d: absent, explicit none, and every enabled pattern
//===----------------------------------------------------------------------===//

// CHECK-LABEL: define void @tma_load_cluster_1d_validate_pattern
// CHECK-SAME: (ptr %[[TMA:[0-9]+]], ptr addrspace(7) %[[DST:[0-9]+]], ptr addrspace(3) %[[BAR:[0-9]+]], i32 %[[CRD:[0-9]+]]) {
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.1d.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[CRD]], i16 0, i64 0, i1 false, i1 false, i32 0, /* flag_valid_pattern=disabled */ i32 0)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.1d.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[CRD]], i16 0, i64 0, i1 false, i1 false, i32 0, /* flag_valid_pattern=disabled */ i32 0)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.1d.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[CRD]], i16 0, i64 0, i1 false, i1 false, i32 0, /* flag_valid_pattern=per_16bytes::80000000 */ i32 1)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.1d.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[CRD]], i16 0, i64 0, i1 false, i1 false, i32 0, /* flag_valid_pattern=per_16bytes::8000 */ i32 2)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.1d.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[CRD]], i16 0, i64 0, i1 false, i1 false, i32 0, /* flag_valid_pattern=per_16bytes::80 */ i32 3)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.1d.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[CRD]], i16 0, i64 0, i1 false, i1 false, i32 0, /* flag_valid_pattern=per_16bytes::8 */ i32 4)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.1d.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[CRD]], i16 0, i64 0, i1 false, i1 false, i32 0, /* flag_valid_pattern=per_element::ff */ i32 5)
// CHECK-NEXT: ret void
// CHECK-NEXT: }
llvm.func @tma_load_cluster_1d_validate_pattern(%tma: !llvm.ptr, %dest: !llvm.ptr<7>, %bar: !llvm.ptr<3>, %crd0: i32) {
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] mode = tile : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] validate_pattern = none mode = tile : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] validate_pattern = per_16bytes_80000000 mode = tile : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] validate_pattern = per_16bytes_8000 mode = tile : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] validate_pattern = per_16bytes_80 mode = tile : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] validate_pattern = per_16bytes_8 mode = tile : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] validate_pattern = per_element_ff mode = tile : !llvm.ptr<7>, !llvm.ptr
  llvm.return
}

// CHECK-LABEL: define void @tma_load_cta_1d_validate_pattern
// CHECK-SAME: (ptr %[[TMA:[0-9]+]], ptr addrspace(3) %[[DST:[0-9]+]], ptr addrspace(3) %[[BAR:[0-9]+]], i32 %[[CRD:[0-9]+]]) {
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.1d(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[CRD]], i64 0, i1 false, /* flag_valid_pattern=disabled */ i32 0)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.1d(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[CRD]], i64 0, i1 false, /* flag_valid_pattern=disabled */ i32 0)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.1d(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[CRD]], i64 0, i1 false, /* flag_valid_pattern=per_16bytes::80000000 */ i32 1)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.1d(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[CRD]], i64 0, i1 false, /* flag_valid_pattern=per_16bytes::8000 */ i32 2)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.1d(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[CRD]], i64 0, i1 false, /* flag_valid_pattern=per_16bytes::80 */ i32 3)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.1d(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[CRD]], i64 0, i1 false, /* flag_valid_pattern=per_16bytes::8 */ i32 4)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.1d(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[CRD]], i64 0, i1 false, /* flag_valid_pattern=per_element::ff */ i32 5)
// CHECK-NEXT: ret void
// CHECK-NEXT: }
llvm.func @tma_load_cta_1d_validate_pattern(%tma: !llvm.ptr, %dest: !llvm.ptr<3>, %bar: !llvm.ptr<3>, %crd0: i32) {
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] mode = tile cta_only = true : !llvm.ptr<3>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] validate_pattern = none mode = tile cta_only = true : !llvm.ptr<3>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] validate_pattern = per_16bytes_80000000 mode = tile cta_only = true : !llvm.ptr<3>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] validate_pattern = per_16bytes_8000 mode = tile cta_only = true : !llvm.ptr<3>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] validate_pattern = per_16bytes_80 mode = tile cta_only = true : !llvm.ptr<3>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] validate_pattern = per_16bytes_8 mode = tile cta_only = true : !llvm.ptr<3>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] validate_pattern = per_element_ff mode = tile cta_only = true : !llvm.ptr<3>, !llvm.ptr
  llvm.return
}

//===----------------------------------------------------------------------===//
// Every remaining ID-table entry for shared::cluster (AS7)
//===----------------------------------------------------------------------===//

// CHECK-LABEL: define void @tma_load_cluster_modes_validate_pattern
// CHECK-SAME: (ptr %[[TMA:[0-9]+]], ptr addrspace(7) %[[DST:[0-9]+]], ptr addrspace(3) %[[BAR:[0-9]+]], i32 %[[C0:[0-9]+]], i32 %[[C1:[0-9]+]], i32 %[[C2:[0-9]+]], i32 %[[C3:[0-9]+]], i32 %[[C4:[0-9]+]], i16 %[[O0:[0-9]+]], i16 %[[O1:[0-9]+]], i16 %[[O2:[0-9]+]]) {
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.2d.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[C0]], i32 %[[C1]], i16 0, i64 0, i1 false, i1 false, i32 0, /* flag_valid_pattern=per_16bytes::80000000 */ i32 1)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.3d.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[C0]], i32 %[[C1]], i32 %[[C2]], i16 0, i64 0, i1 false, i1 false, i32 0, /* flag_valid_pattern=per_16bytes::8000 */ i32 2)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.4d.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[C0]], i32 %[[C1]], i32 %[[C2]], i32 %[[C3]], i16 0, i64 0, i1 false, i1 false, i32 0, /* flag_valid_pattern=per_16bytes::80 */ i32 3)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.5d.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[C0]], i32 %[[C1]], i32 %[[C2]], i32 %[[C3]], i32 %[[C4]], i16 0, i64 0, i1 false, i1 false, i32 0, /* flag_valid_pattern=per_16bytes::8 */ i32 4)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.im2col.3d.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[C0]], i32 %[[C1]], i32 %[[C2]], i16 %[[O0]], i16 0, i64 0, i1 false, i1 false, i32 0, /* flag_valid_pattern=per_element::ff */ i32 5)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.im2col.4d.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[C0]], i32 %[[C1]], i32 %[[C2]], i32 %[[C3]], i16 %[[O0]], i16 %[[O1]], i16 0, i64 0, i1 false, i1 false, i32 0, /* flag_valid_pattern=per_16bytes::80000000 */ i32 1)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.im2col.5d.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[C0]], i32 %[[C1]], i32 %[[C2]], i32 %[[C3]], i32 %[[C4]], i16 %[[O0]], i16 %[[O1]], i16 %[[O2]], i16 0, i64 0, i1 false, i1 false, i32 0, /* flag_valid_pattern=per_16bytes::8000 */ i32 2)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.im2col.w.3d.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[C0]], i32 %[[C1]], i32 %[[C2]], i16 %[[O0]], i16 %[[O1]], i16 0, i64 0, i1 false, i1 false, i32 0, /* flag_valid_pattern=per_16bytes::80 */ i32 3)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.im2col.w.4d.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[C0]], i32 %[[C1]], i32 %[[C2]], i32 %[[C3]], i16 %[[O0]], i16 %[[O1]], i16 0, i64 0, i1 false, i1 false, i32 0, /* flag_valid_pattern=per_16bytes::8 */ i32 4)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.im2col.w.5d.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[C0]], i32 %[[C1]], i32 %[[C2]], i32 %[[C3]], i32 %[[C4]], i16 %[[O0]], i16 %[[O1]], i16 0, i64 0, i1 false, i1 false, i32 0, /* flag_valid_pattern=per_element::ff */ i32 5)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.im2col.w.128.3d.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[C0]], i32 %[[C1]], i32 %[[C2]], i16 %[[O0]], i16 %[[O1]], i16 0, i64 0, i1 false, i1 false, i32 0, /* flag_valid_pattern=per_16bytes::80000000 */ i32 1)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.im2col.w.128.4d.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[C0]], i32 %[[C1]], i32 %[[C2]], i32 %[[C3]], i16 %[[O0]], i16 %[[O1]], i16 0, i64 0, i1 false, i1 false, i32 0, /* flag_valid_pattern=per_16bytes::8000 */ i32 2)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.im2col.w.128.5d.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[C0]], i32 %[[C1]], i32 %[[C2]], i32 %[[C3]], i32 %[[C4]], i16 %[[O0]], i16 %[[O1]], i16 0, i64 0, i1 false, i1 false, i32 0, /* flag_valid_pattern=per_16bytes::80 */ i32 3)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.gather4.2d.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[C0]], i32 %[[C1]], i32 %[[C2]], i32 %[[C3]], i32 %[[C4]], i16 0, i64 0, i1 false, i1 false, i32 0, /* flag_valid_pattern=per_element::ff */ i32 5)
// CHECK-NEXT: ret void
// CHECK-NEXT: }
llvm.func @tma_load_cluster_modes_validate_pattern(%tma: !llvm.ptr, %dest: !llvm.ptr<7>, %bar: !llvm.ptr<3>, %crd0: i32, %crd1: i32, %crd2: i32, %crd3: i32, %crd4: i32, %off0: i16, %off1: i16, %off2: i16) {
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1] validate_pattern = per_16bytes_80000000 mode = tile : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2] validate_pattern = per_16bytes_8000 mode = tile : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3] validate_pattern = per_16bytes_80 mode = tile : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3, %crd4] validate_pattern = per_16bytes_8 mode = tile : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2] im2col[%off0] validate_pattern = per_element_ff mode = im2col : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3] im2col[%off0, %off1] validate_pattern = per_16bytes_80000000 mode = im2col : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3, %crd4] im2col[%off0, %off1, %off2] validate_pattern = per_16bytes_8000 mode = im2col : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2] im2col[%off0, %off1] validate_pattern = per_16bytes_80 mode = im2col_w : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3] im2col[%off0, %off1] validate_pattern = per_16bytes_8 mode = im2col_w : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3, %crd4] im2col[%off0, %off1] validate_pattern = per_element_ff mode = im2col_w : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2] im2col[%off0, %off1] validate_pattern = per_16bytes_80000000 mode = im2col_w_128 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3] im2col[%off0, %off1] validate_pattern = per_16bytes_8000 mode = im2col_w_128 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3, %crd4] im2col[%off0, %off1] validate_pattern = per_16bytes_80 mode = im2col_w_128 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3, %crd4] validate_pattern = per_element_ff mode = tile_gather4 : !llvm.ptr<7>, !llvm.ptr
  llvm.return
}

//===----------------------------------------------------------------------===//
// Every remaining ID-table entry for shared::cta (AS3)
//===----------------------------------------------------------------------===//

// CHECK-LABEL: define void @tma_load_cta_modes_validate_pattern
// CHECK-SAME: (ptr %[[TMA:[0-9]+]], ptr addrspace(3) %[[DST:[0-9]+]], ptr addrspace(3) %[[BAR:[0-9]+]], i32 %[[C0:[0-9]+]], i32 %[[C1:[0-9]+]], i32 %[[C2:[0-9]+]], i32 %[[C3:[0-9]+]], i32 %[[C4:[0-9]+]], i16 %[[O0:[0-9]+]], i16 %[[O1:[0-9]+]], i16 %[[O2:[0-9]+]]) {
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.2d(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[C0]], i32 %[[C1]], i64 0, i1 false, /* flag_valid_pattern=per_element::ff */ i32 5)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.3d(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[C0]], i32 %[[C1]], i32 %[[C2]], i64 0, i1 false, /* flag_valid_pattern=per_16bytes::8 */ i32 4)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.4d(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[C0]], i32 %[[C1]], i32 %[[C2]], i32 %[[C3]], i64 0, i1 false, /* flag_valid_pattern=per_16bytes::80 */ i32 3)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.5d(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[C0]], i32 %[[C1]], i32 %[[C2]], i32 %[[C3]], i32 %[[C4]], i64 0, i1 false, /* flag_valid_pattern=per_16bytes::8000 */ i32 2)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.im2col.3d(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[C0]], i32 %[[C1]], i32 %[[C2]], i16 %[[O0]], i64 0, i1 false, /* flag_valid_pattern=per_16bytes::80000000 */ i32 1)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.im2col.4d(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[C0]], i32 %[[C1]], i32 %[[C2]], i32 %[[C3]], i16 %[[O0]], i16 %[[O1]], i64 0, i1 false, /* flag_valid_pattern=per_element::ff */ i32 5)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.im2col.5d(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[C0]], i32 %[[C1]], i32 %[[C2]], i32 %[[C3]], i32 %[[C4]], i16 %[[O0]], i16 %[[O1]], i16 %[[O2]], i64 0, i1 false, /* flag_valid_pattern=per_16bytes::8 */ i32 4)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.im2col.w.3d(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[C0]], i32 %[[C1]], i32 %[[C2]], i16 %[[O0]], i16 %[[O1]], i64 0, i1 false, /* flag_valid_pattern=per_16bytes::80 */ i32 3)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.im2col.w.4d(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[C0]], i32 %[[C1]], i32 %[[C2]], i32 %[[C3]], i16 %[[O0]], i16 %[[O1]], i64 0, i1 false, /* flag_valid_pattern=per_16bytes::8000 */ i32 2)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.im2col.w.5d(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[C0]], i32 %[[C1]], i32 %[[C2]], i32 %[[C3]], i32 %[[C4]], i16 %[[O0]], i16 %[[O1]], i64 0, i1 false, /* flag_valid_pattern=per_16bytes::80000000 */ i32 1)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.im2col.w.128.3d(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[C0]], i32 %[[C1]], i32 %[[C2]], i16 %[[O0]], i16 %[[O1]], i64 0, i1 false, /* flag_valid_pattern=per_element::ff */ i32 5)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.im2col.w.128.4d(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[C0]], i32 %[[C1]], i32 %[[C2]], i32 %[[C3]], i16 %[[O0]], i16 %[[O1]], i64 0, i1 false, /* flag_valid_pattern=per_16bytes::8 */ i32 4)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.im2col.w.128.5d(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[C0]], i32 %[[C1]], i32 %[[C2]], i32 %[[C3]], i32 %[[C4]], i16 %[[O0]], i16 %[[O1]], i64 0, i1 false, /* flag_valid_pattern=per_16bytes::80 */ i32 3)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.gather4.2d(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[C0]], i32 %[[C1]], i32 %[[C2]], i32 %[[C3]], i32 %[[C4]], i64 0, i1 false, /* flag_valid_pattern=per_16bytes::8000 */ i32 2)
// CHECK-NEXT: ret void
// CHECK-NEXT: }
llvm.func @tma_load_cta_modes_validate_pattern(%tma: !llvm.ptr, %dest: !llvm.ptr<3>, %bar: !llvm.ptr<3>, %crd0: i32, %crd1: i32, %crd2: i32, %crd3: i32, %crd4: i32, %off0: i16, %off1: i16, %off2: i16) {
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1] validate_pattern = per_element_ff mode = tile cta_only = true : !llvm.ptr<3>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2] validate_pattern = per_16bytes_8 mode = tile cta_only = true : !llvm.ptr<3>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3] validate_pattern = per_16bytes_80 mode = tile cta_only = true : !llvm.ptr<3>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3, %crd4] validate_pattern = per_16bytes_8000 mode = tile cta_only = true : !llvm.ptr<3>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2] im2col[%off0] validate_pattern = per_16bytes_80000000 mode = im2col cta_only = true : !llvm.ptr<3>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3] im2col[%off0, %off1] validate_pattern = per_element_ff mode = im2col cta_only = true : !llvm.ptr<3>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3, %crd4] im2col[%off0, %off1, %off2] validate_pattern = per_16bytes_8 mode = im2col cta_only = true : !llvm.ptr<3>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2] im2col[%off0, %off1] validate_pattern = per_16bytes_80 mode = im2col_w cta_only = true : !llvm.ptr<3>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3] im2col[%off0, %off1] validate_pattern = per_16bytes_8000 mode = im2col_w cta_only = true : !llvm.ptr<3>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3, %crd4] im2col[%off0, %off1] validate_pattern = per_16bytes_80000000 mode = im2col_w cta_only = true : !llvm.ptr<3>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2] im2col[%off0, %off1] validate_pattern = per_element_ff mode = im2col_w_128 cta_only = true : !llvm.ptr<3>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3] im2col[%off0, %off1] validate_pattern = per_16bytes_8 mode = im2col_w_128 cta_only = true : !llvm.ptr<3>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3, %crd4] im2col[%off0, %off1] validate_pattern = per_16bytes_80 mode = im2col_w_128 cta_only = true : !llvm.ptr<3>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0, %crd1, %crd2, %crd3, %crd4] validate_pattern = per_16bytes_8000 mode = tile_gather4 cta_only = true : !llvm.ptr<3>, !llvm.ptr
  llvm.return
}

//===----------------------------------------------------------------------===//
// Cluster TILE with cta_1 / cta_2 groups and multicast/cache combinations
//===----------------------------------------------------------------------===//

// CHECK-LABEL: define void @tma_load_cluster_group_validate_pattern
// CHECK-SAME: (ptr %[[TMA:[0-9]+]], ptr addrspace(7) %[[DST:[0-9]+]], ptr addrspace(3) %[[BAR:[0-9]+]], i32 %[[CRD:[0-9]+]], i16 %[[MC:[0-9]+]], i64 %[[CH:[0-9]+]]) {
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.1d.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[CRD]], i16 0, i64 0, i1 false, i1 false, i32 1, /* flag_valid_pattern=per_16bytes::80 */ i32 3)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.1d.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[CRD]], i16 %[[MC]], i64 %[[CH]], i1 true, i1 true, i32 1, /* flag_valid_pattern=per_16bytes::8000 */ i32 2)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.1d.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[CRD]], i16 0, i64 0, i1 false, i1 false, i32 2, /* flag_valid_pattern=per_16bytes::8 */ i32 4)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.tile.1d.i16(ptr addrspace(7) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[CRD]], i16 %[[MC]], i64 %[[CH]], i1 true, i1 true, i32 2, /* flag_valid_pattern=per_element::ff */ i32 5)
// CHECK-NEXT: ret void
// CHECK-NEXT: }
llvm.func @tma_load_cluster_group_validate_pattern(%tma: !llvm.ptr, %dest: !llvm.ptr<7>, %bar: !llvm.ptr<3>, %crd0: i32, %mc: i16, %ch: i64) {
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] validate_pattern = per_16bytes_80 mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] multicast_mask = %mc l2_cache_hint = %ch validate_pattern = per_16bytes_8000 mode = tile group = cta_1 : !llvm.ptr<7>, !llvm.ptr, i16
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] validate_pattern = per_16bytes_8 mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] multicast_mask = %mc l2_cache_hint = %ch validate_pattern = per_element_ff mode = tile group = cta_2 : !llvm.ptr<7>, !llvm.ptr, i16
  llvm.return
}

//===----------------------------------------------------------------------===//
// CTA TILE with and without cache hint (shorter call tail)
//===----------------------------------------------------------------------===//

// CHECK-LABEL: define void @tma_load_cta_cache_validate_pattern
// CHECK-SAME: (ptr %[[TMA:[0-9]+]], ptr addrspace(3) %[[DST:[0-9]+]], ptr addrspace(3) %[[BAR:[0-9]+]], i32 %[[CRD:[0-9]+]], i64 %[[CH:[0-9]+]]) {
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.1d(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[CRD]], i64 0, i1 false, /* flag_valid_pattern=per_16bytes::80 */ i32 3)
// CHECK-NEXT: call void @llvm.nvvm.cp.async.bulk.tensor.g2s.cta.tile.1d(ptr addrspace(3) %[[DST]], ptr addrspace(3) %[[BAR]], ptr %[[TMA]], i32 %[[CRD]], i64 %[[CH]], i1 true, /* flag_valid_pattern=per_16bytes::8 */ i32 4)
// CHECK-NEXT: ret void
// CHECK-NEXT: }
llvm.func @tma_load_cta_cache_validate_pattern(%tma: !llvm.ptr, %dest: !llvm.ptr<3>, %bar: !llvm.ptr<3>, %crd0: i32, %ch: i64) {
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] validate_pattern = per_16bytes_80 mode = tile cta_only = true : !llvm.ptr<3>, !llvm.ptr
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%crd0] l2_cache_hint = %ch validate_pattern = per_16bytes_8 mode = tile cta_only = true : !llvm.ptr<3>, !llvm.ptr
  llvm.return
}
