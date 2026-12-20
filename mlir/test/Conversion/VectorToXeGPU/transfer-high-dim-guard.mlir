// RUN: mlir-opt %s --xevm-attach-target='module=xevm_* O=3 chip=pvc' -convert-vector-to-xegpu -split-input-file | FileCheck %s

// A high-D read with unit leading tile dims is loaded from a slice of its plane,
// so the boundary check stops at the plane's last row. Leading positions that
// may be out of range are guarded: the slice's base would be unmapped there.
gpu.module @xevm_module {
gpu.func @load_dynamic_batch_row_tail(%source: memref<?x?x?x?xf16>,
    %b: index, %h: index, %i: index) -> vector<1x1x16x32xf16> {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f16
  %0 = vector.transfer_read %source[%b, %h, %i, %c0], %pad
    : memref<?x?x?x?xf16>, vector<1x1x16x32xf16>
  gpu.return %0 : vector<1x1x16x32xf16>
}

// CHECK-LABEL:  @load_dynamic_batch_row_tail(
// CHECK-SAME:   %[[SRC:.+]]: memref<?x?x?x?xf16>, %[[B:.+]]: index, %[[H:.+]]: index, %[[I:.+]]: index
// CHECK-DAG:    %[[PAD:.+]] = arith.constant dense<0.000000e+00> : vector<1x1x16x32xf16>
// CHECK-DAG:    %[[C0:.+]] = arith.constant 0 : index
// CHECK-DAG:    %[[C1:.+]] = arith.constant 1 : index
// CHECK:        %[[DIM0:.+]] = memref.dim %[[SRC]], %[[C0]]
// CHECK:        %[[IN0:.+]] = arith.cmpi ult, %[[B]], %[[DIM0]] : index
// CHECK:        %[[DIM1:.+]] = memref.dim %[[SRC]], %[[C1]]
// CHECK:        %[[IN1:.+]] = arith.cmpi ult, %[[H]], %[[DIM1]] : index
// CHECK:        %[[GUARD:.+]] = arith.andi %[[IN0]], %[[IN1]] : i1
// CHECK:        %[[RES:.+]] = scf.if %[[GUARD]] -> (vector<1x1x16x32xf16>) {
// CHECK:          %[[PLANE:.+]] = memref.subview %[[SRC]][%[[B]], %[[H]], 0, 0] [1, 1, {{.+}}, {{.+}}]
// CHECK:          %[[DESC:.+]] = xegpu.create_nd_tdesc %[[PLANE]]
// CHECK-SAME:       -> !xegpu.tensor_desc<1x1x16x32xf16
// CHECK:          %[[VEC:.+]] = xegpu.load_nd %[[DESC]][0, 0, %[[I]], 0]
// CHECK:          scf.yield %[[VEC]]
// CHECK:        } else {
// CHECK:          scf.yield %[[PAD]]
// CHECK:        }
// CHECK:        gpu.return %[[RES]]
}

// -----
// Leading dims declared in bounds need no guard; the read still comes from a
// slice of its plane.
gpu.module @xevm_module {
gpu.func @load_in_bounds_batch_row_tail(%source: memref<?x?x?x?xf16>,
    %b: index, %h: index, %i: index) -> vector<1x1x16x32xf16> {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f16
  %0 = vector.transfer_read %source[%b, %h, %i, %c0], %pad
    {in_bounds = [true, true, false, true]}
    : memref<?x?x?x?xf16>, vector<1x1x16x32xf16>
  gpu.return %0 : vector<1x1x16x32xf16>
}

// CHECK-LABEL:  @load_in_bounds_batch_row_tail(
// CHECK-SAME:   %[[SRC:.+]]: memref<?x?x?x?xf16>, %[[B:.+]]: index, %[[H:.+]]: index, %[[I:.+]]: index
// CHECK-NOT:    scf.if
// CHECK:        %[[PLANE:.+]] = memref.subview %[[SRC]][%[[B]], %[[H]], 0, 0] [1, 1, {{.+}}, {{.+}}]
// CHECK:        %[[DESC:.+]] = xegpu.create_nd_tdesc %[[PLANE]]
// CHECK:        xegpu.load_nd %[[DESC]][0, 0, %[[I]], 0] {{.*}} -> vector<1x1x16x32xf16>
}

// -----
// A dynamic leading position of a store is guarded the same way; an
// out-of-range store is skipped.
gpu.module @xevm_module {
gpu.func @store_dynamic_batch(%vec: vector<1x16x32xf16>,
    %dest: memref<?x?x?xf16>, %b: index, %i: index) {
  %c0 = arith.constant 0 : index
  vector.transfer_write %vec, %dest[%b, %i, %c0]
    {in_bounds = [false, true, true]}
    : vector<1x16x32xf16>, memref<?x?x?xf16>
  gpu.return
}

// CHECK-LABEL:  @store_dynamic_batch(
// CHECK-SAME:   %[[VEC:.+]]: vector<1x16x32xf16>, %[[DEST:.+]]: memref<?x?x?xf16>, %[[B:.+]]: index, %[[I:.+]]: index
// CHECK:        %[[IN0:.+]] = arith.cmpi ult, %[[B]], %{{.+}} : index
// CHECK:        scf.if %[[IN0]] {
// CHECK:          %[[PLANE:.+]] = memref.subview %[[DEST]][%[[B]], 0, 0] [1, {{.+}}, {{.+}}]
// CHECK:          %[[DESC:.+]] = xegpu.create_nd_tdesc %[[PLANE]]
// CHECK:          xegpu.store_nd %[[VEC]], %[[DESC]][0, %[[I]], 0]
// CHECK:        }
}

// -----
// A leading dim declared in bounds is still guarded where the mask may mask
// it: the mask is dropped for the block load, so the guard takes its place.
// Here the mask cuts the batch dim but keeps the head dim whole.
gpu.module @xevm_module {
gpu.func @load_masked_dynamic_batch(%source: memref<?x?x?x?xf16>,
    %b: index, %h: index, %i: index) -> vector<1x1x16x32xf16> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c32 = arith.constant 32 : index
  %pad = arith.constant 0.0 : f16
  %d0 = memref.dim %source, %c0 : memref<?x?x?x?xf16>
  %d2 = memref.dim %source, %c2 : memref<?x?x?x?xf16>
  %batches = arith.subi %d0, %b : index
  %rows = arith.subi %d2, %i : index
  %mask = vector.create_mask %batches, %c1, %rows, %c32 : vector<1x1x16x32xi1>
  %0 = vector.mask %mask {
    vector.transfer_read %source[%b, %h, %i, %c0], %pad
      {in_bounds = [true, true, true, true]}
      : memref<?x?x?x?xf16>, vector<1x1x16x32xf16>
  } : vector<1x1x16x32xi1> -> vector<1x1x16x32xf16>
  gpu.return %0 : vector<1x1x16x32xf16>
}

// CHECK-LABEL:  @load_masked_dynamic_batch(
// CHECK-SAME:   %[[SRC:.+]]: memref<?x?x?x?xf16>, %[[B:.+]]: index, %[[H:.+]]: index, %[[I:.+]]: index
// CHECK-NOT:    vector.mask
// CHECK:        %[[DIM0:.+]] = memref.dim %[[SRC]], %{{.+}}
// CHECK:        %[[GUARD:.+]] = arith.cmpi ult, %[[B]], %[[DIM0]] : index
// CHECK-NOT:    arith.cmpi ult, %[[H]]
// CHECK:        scf.if %[[GUARD]] -> (vector<1x1x16x32xf16>) {
// CHECK:          %[[PLANE:.+]] = memref.subview %[[SRC]][%[[B]], %[[H]], 0, 0] [1, 1, {{.+}}, {{.+}}]
// CHECK:          %[[DESC:.+]] = xegpu.create_nd_tdesc %[[PLANE]]
// CHECK:          xegpu.load_nd %[[DESC]][0, 0, %[[I]], 0]
// CHECK:        } else {
}

// -----
// The masked form of load_dynamic_batch_row_tail, which producers emit once
// in_bounds is gone: every dim is declared in bounds and its tail is masked.
// The mask is dropped for the same guarded plane-slice load - the guard takes
// the leading dims, the plane's boundary check the rows and columns.
gpu.module @xevm_module {
gpu.func @load_masked_dynamic_batch_row_tail(%source: memref<?x?x?x?xf16>,
    %b: index, %h: index, %i: index) -> vector<1x1x16x32xf16> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %pad = arith.constant 0.0 : f16
  %d0 = memref.dim %source, %c0 : memref<?x?x?x?xf16>
  %d1 = memref.dim %source, %c1 : memref<?x?x?x?xf16>
  %d2 = memref.dim %source, %c2 : memref<?x?x?x?xf16>
  %d3 = memref.dim %source, %c3 : memref<?x?x?x?xf16>
  %nb = arith.subi %d0, %b : index
  %nh = arith.subi %d1, %h : index
  %nr = arith.subi %d2, %i : index
  %mask = vector.create_mask %nb, %nh, %nr, %d3 : vector<1x1x16x32xi1>
  %0 = vector.mask %mask {
    vector.transfer_read %source[%b, %h, %i, %c0], %pad
      {in_bounds = [true, true, true, true]}
      : memref<?x?x?x?xf16>, vector<1x1x16x32xf16>
  } : vector<1x1x16x32xi1> -> vector<1x1x16x32xf16>
  gpu.return %0 : vector<1x1x16x32xf16>
}

// CHECK-LABEL:  @load_masked_dynamic_batch_row_tail(
// CHECK-SAME:   %[[SRC:.+]]: memref<?x?x?x?xf16>, %[[B:.+]]: index, %[[H:.+]]: index, %[[I:.+]]: index
// CHECK-DAG:    %[[PAD:.+]] = arith.constant dense<0.000000e+00> : vector<1x1x16x32xf16>
// CHECK-NOT:    vector.mask
// CHECK:        %[[IN0:.+]] = arith.cmpi ult, %[[B]], %{{.+}} : index
// CHECK:        %[[IN1:.+]] = arith.cmpi ult, %[[H]], %{{.+}} : index
// CHECK:        %[[GUARD:.+]] = arith.andi %[[IN0]], %[[IN1]] : i1
// CHECK:        %[[RES:.+]] = scf.if %[[GUARD]] -> (vector<1x1x16x32xf16>) {
// CHECK:          %[[PLANE:.+]] = memref.subview %[[SRC]][%[[B]], %[[H]], 0, 0] [1, 1, {{.+}}, {{.+}}]
// CHECK:          %[[DESC:.+]] = xegpu.create_nd_tdesc %[[PLANE]]
// CHECK-SAME:       -> !xegpu.tensor_desc<1x1x16x32xf16
// CHECK:          %[[VEC:.+]] = xegpu.load_nd %[[DESC]][0, 0, %[[I]], 0]
// CHECK:          scf.yield %[[VEC]]
// CHECK:        } else {
// CHECK:          scf.yield %[[PAD]]
// CHECK:        }
// CHECK:        gpu.return %[[RES]]
}
