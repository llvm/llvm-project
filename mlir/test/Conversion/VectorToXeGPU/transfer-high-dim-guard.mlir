// RUN: mlir-opt %s --xevm-attach-target='module=xevm_* O=3 chip=pvc' -convert-vector-to-xegpu -split-input-file | FileCheck %s

// A mask that may keep fewer rows than are in bounds, as for a group that may
// end before the memref does: the source is narrowed to the rows the mask keeps,
// so the boundary check of the plane slice stops where the mask does:
//   offset = clamp(start, 0, dim2)
//   kept = min(clamp(group_rows, 0, 32), dim2 - offset)
gpu.module @xevm_module {
gpu.func @load_masked_group_rows(%source: memref<?x?x?x128xf16>,
    %b: index, %h: index, %start: index, %k: index, %group_rows: index)
    -> vector<1x1x32x64xf16> {
  %c1 = arith.constant 1 : index
  %c64 = arith.constant 64 : index
  %pad = arith.constant 0.0 : f16
  %mask = vector.create_mask %c1, %c1, %group_rows, %c64
    : vector<1x1x32x64xi1>
  %0 = vector.mask %mask {
    vector.transfer_read %source[%b, %h, %start, %k], %pad
      {in_bounds = [true, true, true, true]}
      : memref<?x?x?x128xf16>, vector<1x1x32x64xf16>
  } : vector<1x1x32x64xi1> -> vector<1x1x32x64xf16>
  gpu.return %0 : vector<1x1x32x64xf16>
}

// CHECK-LABEL:  @load_masked_group_rows(
// CHECK-SAME:   %[[SRC:.+]]: memref<?x?x?x128xf16>, %[[B:.+]]: index, %[[H:.+]]: index, %[[START:.+]]: index, %[[K:.+]]: index, %[[GROUP_ROWS:.+]]: index
// CHECK-NOT:    vector.mask
// CHECK-DAG:    %[[C0:.+]] = arith.constant 0 : index
// CHECK-DAG:    %[[C1:.+]] = arith.constant 1 : index
// CHECK-DAG:    %[[C2:.+]] = arith.constant 2 : index
// CHECK-DAG:    %[[C32:.+]] = arith.constant 32 : index
// CHECK-DAG:    %[[DIM0:.+]] = memref.dim %[[SRC]], %[[C0]]
// CHECK-DAG:    %[[DIM1:.+]] = memref.dim %[[SRC]], %[[C1]]
// CHECK-DAG:    %[[DIM2:.+]] = memref.dim %[[SRC]], %[[C2]]
// CHECK:        %[[ROWS_LO:.+]] = arith.maxsi %[[GROUP_ROWS]], %[[C0]] : index
// CHECK:        %[[ROWS:.+]] = arith.minsi %[[ROWS_LO]], %[[C32]] : index
// CHECK:        %[[OFFSET_LO:.+]] = arith.maxsi %[[START]], %[[C0]] : index
// CHECK:        %[[OFFSET:.+]] = arith.minsi %[[OFFSET_LO]], %[[DIM2]] : index
// CHECK:        %[[LEFT:.+]] = arith.subi %[[DIM2]], %[[OFFSET]] : index
// CHECK:        %[[KEPT:.+]] = arith.minsi %[[ROWS]], %[[LEFT]] : index
// CHECK:        %[[VIEW:.+]] = memref.subview %[[SRC]][0, 0, %[[OFFSET]], 0] [%[[DIM0]], %[[DIM1]], %[[KEPT]], 128] [1, 1, 1, 1]
// CHECK-NOT:    scf.if
// CHECK:        %{{.+}}, %{{.+}}, %[[SIZES:.+]]:4, %{{.+}}:4 = memref.extract_strided_metadata %[[VIEW]]
// CHECK:        %[[PLANE:.+]] = memref.subview %[[VIEW]][%[[B]], %[[H]], 0, 0] [1, 1, %[[SIZES]]#2, 128] [1, 1, 1, 1]
// CHECK:        %[[DESC:.+]] = xegpu.create_nd_tdesc %[[PLANE]]
// CHECK-SAME:     -> !xegpu.tensor_desc<1x1x32x64xf16
// CHECK:        xegpu.load_nd %[[DESC]][0, 0, 0, %[[K]]]
}

// -----
// A mask whose batch count is unrelated to the memref's size: the source is
// narrowed along the batch dim as along the rows. The access is then at batch 0
// of the kept ones, which the guard checks there is.
gpu.module @xevm_module {
gpu.func @store_masked_group_batch(%vec: vector<1x32x64xf16>,
    %dest: memref<?x?x128xf16>, %b: index, %start: index, %k: index,
    %batches: index, %group_rows: index) {
  %c64 = arith.constant 64 : index
  %mask = vector.create_mask %batches, %group_rows, %c64
    : vector<1x32x64xi1>
  vector.mask %mask {
    vector.transfer_write %vec, %dest[%b, %start, %k]
      {in_bounds = [true, true, true]}
      : vector<1x32x64xf16>, memref<?x?x128xf16>
  } : vector<1x32x64xi1>
  gpu.return
}

// CHECK-LABEL:  @store_masked_group_batch(
// CHECK-SAME:   %[[VEC:.+]]: vector<1x32x64xf16>, %[[DEST:.+]]: memref<?x?x128xf16>, %[[B:.+]]: index, %[[START:.+]]: index, %[[K:.+]]: index, %[[BATCHES:.+]]: index, %[[GROUP_ROWS:.+]]: index
// CHECK-NOT:    vector.mask
// CHECK-DAG:    %[[C0:.+]] = arith.constant 0 : index
// CHECK-DAG:    %[[C1:.+]] = arith.constant 1 : index
// CHECK-DAG:    %[[C32:.+]] = arith.constant 32 : index
// CHECK-DAG:    %[[DIM0:.+]] = memref.dim %[[DEST]], %[[C0]]
// CHECK-DAG:    %[[DIM1:.+]] = memref.dim %[[DEST]], %[[C1]]
// CHECK:        %[[BATCHES_LO:.+]] = arith.maxsi %[[BATCHES]], %[[C0]] : index
// CHECK:        %[[BATCHES_HI:.+]] = arith.minsi %[[BATCHES_LO]], %[[C1]] : index
// CHECK:        %[[B_LO:.+]] = arith.maxsi %[[B]], %[[C0]] : index
// CHECK:        %[[B_OFFSET:.+]] = arith.minsi %[[B_LO]], %[[DIM0]] : index
// CHECK:        %[[B_LEFT:.+]] = arith.subi %[[DIM0]], %[[B_OFFSET]] : index
// CHECK:        %[[B_KEPT:.+]] = arith.minsi %[[BATCHES_HI]], %[[B_LEFT]] : index
// CHECK:        %[[ROWS_LO:.+]] = arith.maxsi %[[GROUP_ROWS]], %[[C0]] : index
// CHECK:        %[[ROWS:.+]] = arith.minsi %[[ROWS_LO]], %[[C32]] : index
// CHECK:        %[[OFFSET_LO:.+]] = arith.maxsi %[[START]], %[[C0]] : index
// CHECK:        %[[OFFSET:.+]] = arith.minsi %[[OFFSET_LO]], %[[DIM1]] : index
// CHECK:        %[[LEFT:.+]] = arith.subi %[[DIM1]], %[[OFFSET]] : index
// CHECK:        %[[KEPT:.+]] = arith.minsi %[[ROWS]], %[[LEFT]] : index
// CHECK:        %[[VIEW:.+]] = memref.subview %[[DEST]][%[[B_OFFSET]], %[[OFFSET]], 0] [%[[B_KEPT]], %[[KEPT]], 128] [1, 1, 1]
// CHECK:        %[[GUARD:.+]] = arith.cmpi ugt, %[[B_KEPT]], %[[C0]] : index
// CHECK:        scf.if %[[GUARD]] {
// CHECK:          %{{.+}}, %{{.+}}, %[[SIZES:.+]]:3, %{{.+}}:3 = memref.extract_strided_metadata %[[VIEW]]
// CHECK:          %[[PLANE:.+]] = memref.subview %[[VIEW]][0, 0, 0] [1, %[[SIZES]]#1, 128] [1, 1, 1]
// CHECK:          %[[DESC:.+]] = xegpu.create_nd_tdesc %[[PLANE]]
// CHECK:          xegpu.store_nd %[[VEC]], %[[DESC]][0, 0, %[[K]]]
}

// -----
// The mask size is checked at offset 0 of a static dim too, where the position
// itself is known to be in bounds.
gpu.module @xevm_module {
gpu.func @load_masked_group_batch_zero_offset(%source: memref<4x64x128xf16>,
    %i: index, %batches: index) -> vector<1x32x64xf16> {
  %c0 = arith.constant 0 : index
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  %pad = arith.constant 0.0 : f16
  %mask = vector.create_mask %batches, %c32, %c64 : vector<1x32x64xi1>
  %0 = vector.mask %mask {
    vector.transfer_read %source[%c0, %i, %c0], %pad
      {in_bounds = [true, true, true]}
      : memref<4x64x128xf16>, vector<1x32x64xf16>
  } : vector<1x32x64xi1> -> vector<1x32x64xf16>
  gpu.return %0 : vector<1x32x64xf16>
}

// CHECK-LABEL:  @load_masked_group_batch_zero_offset(
// CHECK-SAME:   %[[SRC:.+]]: memref<4x64x128xf16>, %[[I:.+]]: index, %[[BATCHES:.+]]: index
// CHECK-DAG:    %[[C0:.+]] = arith.constant 0 : index
// CHECK-DAG:    %[[C1:.+]] = arith.constant 1 : index
// CHECK-DAG:    %[[C4:.+]] = arith.constant 4 : index
// CHECK:        %[[LO:.+]] = arith.maxsi %[[BATCHES]], %[[C0]] : index
// CHECK:        %[[HI:.+]] = arith.minsi %[[LO]], %[[C1]] : index
// CHECK:        %[[KEPT:.+]] = arith.minsi %[[HI]], %[[C4]] : index
// CHECK:        %[[GUARD:.+]] = arith.cmpi ugt, %[[KEPT]], %[[C0]] : index
// CHECK:        scf.if %[[GUARD]] -> (vector<1x32x64xf16>) {
// CHECK:          xegpu.load_nd
// CHECK:        } else {
}

// -----
// A tile tail mask: each dim keeps min(tile size, elements left), which is
// every in-bounds element of the tile, so nothing is narrowed. The guard checks
// the batch dim, and the plane's boundary check the rows and columns.
gpu.module @xevm_module {
gpu.func @load_masked_tile_tail_from_plane(%source: memref<?x?x?xf16>,
    %b: index, %i: index, %j: index) -> vector<1x32x64xf16> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %pad = arith.constant 0.0 : f16
  %d0 = memref.dim %source, %c0 : memref<?x?x?xf16>
  %d1 = memref.dim %source, %c1 : memref<?x?x?xf16>
  %d2 = memref.dim %source, %c2 : memref<?x?x?xf16>
  %nb = affine.min affine_map<(d0)[s0] -> (1, s0 - d0)>(%b)[%d0]
  %nr = affine.min affine_map<(d0)[s0] -> (32, s0 - d0)>(%i)[%d1]
  %nc = affine.min affine_map<(d0)[s0] -> (64, s0 - d0)>(%j)[%d2]
  %mask = vector.create_mask %nb, %nr, %nc : vector<1x32x64xi1>
  %0 = vector.mask %mask {
    vector.transfer_read %source[%b, %i, %j], %pad
      {in_bounds = [true, true, true]}
      : memref<?x?x?xf16>, vector<1x32x64xf16>
  } : vector<1x32x64xi1> -> vector<1x32x64xf16>
  gpu.return %0 : vector<1x32x64xf16>
}

// CHECK-LABEL:  @load_masked_tile_tail_from_plane(
// CHECK-SAME:   %[[SRC:.+]]: memref<?x?x?xf16>, %[[B:.+]]: index, %[[I:.+]]: index, %[[J:.+]]: index
// CHECK-DAG:    %[[PAD:.+]] = arith.constant dense<0.000000e+00> : vector<1x32x64xf16>
// CHECK-DAG:    %[[C0:.+]] = arith.constant 0 : index
// CHECK-DAG:    %[[DIM0:.+]] = memref.dim %[[SRC]], %[[C0]]
// CHECK-NOT:    vector.mask
// CHECK-NOT:    memref.subview
// CHECK:        %[[GUARD:.+]] = arith.cmpi ult, %[[B]], %[[DIM0]] : index
// CHECK:        %[[RES:.+]] = scf.if %[[GUARD]] -> (vector<1x32x64xf16>) {
// CHECK:          %[[PLANE:.+]] = memref.subview %[[SRC]][%[[B]], 0, 0] [1, {{.+}}, {{.+}}]
// CHECK:          %[[DESC:.+]] = xegpu.create_nd_tdesc %[[PLANE]]
// CHECK:          %[[VEC:.+]] = xegpu.load_nd %[[DESC]][0, %[[I]], %[[J]]]
// CHECK:          scf.yield %[[VEC]]
// CHECK:        } else {
// CHECK:          scf.yield %[[PAD]]
// CHECK:        }
// CHECK:        gpu.return %[[RES]]
}

// -----
// The same for a vector without the batch dim: its mask says nothing about %b,
// which must be in bounds, so there is no guard.
gpu.module @xevm_module {
gpu.func @load_masked_2d_tile_tail_from_plane(%source: memref<?x?x?xf16>,
    %b: index, %i: index, %j: index) -> vector<32x64xf16> {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %pad = arith.constant 0.0 : f16
  %d1 = memref.dim %source, %c1 : memref<?x?x?xf16>
  %d2 = memref.dim %source, %c2 : memref<?x?x?xf16>
  %nr = affine.min affine_map<(d0)[s0] -> (32, s0 - d0)>(%i)[%d1]
  %nc = affine.min affine_map<(d0)[s0] -> (64, s0 - d0)>(%j)[%d2]
  %mask = vector.create_mask %nr, %nc : vector<32x64xi1>
  %0 = vector.mask %mask {
    vector.transfer_read %source[%b, %i, %j], %pad
      {in_bounds = [true, true]}
      : memref<?x?x?xf16>, vector<32x64xf16>
  } : vector<32x64xi1> -> vector<32x64xf16>
  gpu.return %0 : vector<32x64xf16>
}

// CHECK-LABEL:  @load_masked_2d_tile_tail_from_plane(
// CHECK-SAME:   %[[SRC:.+]]: memref<?x?x?xf16>, %[[B:.+]]: index, %[[I:.+]]: index, %[[J:.+]]: index
// CHECK-NEXT:     %{{.+}}, %{{.+}}, %[[SIZES:.+]]:3, %{{.+}}:3 = memref.extract_strided_metadata %[[SRC]]
// CHECK-NEXT:     %[[PLANE:.+]] = memref.subview %[[SRC]][%[[B]], 0, 0] [1, %[[SIZES]]#1, %[[SIZES]]#2] [1, 1, 1]
// CHECK-NEXT:     %[[DESC:.+]] = xegpu.create_nd_tdesc %[[PLANE]]
// CHECK-NEXT:     %[[VEC:.+]] = xegpu.load_nd %[[DESC]][%[[I]], %[[J]]]
// CHECK-NEXT:     gpu.return %[[VEC]]
}

// -----
// A write to a batch known to be out of bounds is erased.
gpu.module @xevm_module {
gpu.func @store_masked_batch_past_end(%vec: vector<1x32x64xf16>,
    %dest: memref<4x64x128xf16>, %i: index) {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  %mask = vector.create_mask %c0, %c32, %c64 : vector<1x32x64xi1>
  vector.mask %mask {
    vector.transfer_write %vec, %dest[%c4, %i, %c0]
      {in_bounds = [true, true, true]}
      : vector<1x32x64xf16>, memref<4x64x128xf16>
  } : vector<1x32x64xi1>
  gpu.return
}

// CHECK-LABEL:  @store_masked_batch_past_end(
// CHECK-NEXT:     gpu.return
}
