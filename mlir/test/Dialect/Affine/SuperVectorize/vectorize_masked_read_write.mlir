// RUN: mlir-opt %s -affine-super-vectorize="virtual-vector-size=8" | FileCheck %s

// CHECK-DAG: #[[$MAP_LEFT:.*]] = affine_map<(d0)[s0] -> (-d0 + s0)>

// Verify the masks of the vectorized reads and writes: each one enables what is
// left of the memref from the transfer index. A write also disables the lanes
// past the trip count of its loops.

// CHECK-LABEL: func.func @shifted_read
// CHECK:         affine.for %[[IV:.*]] = 0 to 63 step 8
// CHECK:           affine.apply #{{.*}}(%[[IV]])
// CHECK:           %[[IDX:.*]] = affine.apply #{{.*}}(%[[IV]])
// CHECK:           %[[SIZE:.*]] = arith.subi %{{.*}}, %[[IDX]] : index
// CHECK:           %[[MASK:.*]] = vector.create_mask %[[SIZE]] : vector<8xi1>
// CHECK:           vector.mask %[[MASK]] { vector.transfer_read %{{.*}}[%[[IDX]]]
func.func @shifted_read(%src: memref<64xf32>, %dst: memref<64xf32>) {
  affine.for %i = 0 to 63 {
    %v = affine.load %src[%i + 1] : memref<64xf32>
    affine.store %v, %dst[%i] : memref<64xf32>
  }
  return
}

// CHECK-LABEL: func.func @shifted_write
// CHECK:         affine.for %[[IV:.*]] = 0 to 60 step 8
// CHECK:           affine.apply #{{.*}}(%[[IV]])
// CHECK:           %[[IDX:.*]] = affine.apply #{{.*}}(%[[IV]])
// CHECK:           %[[SIZE:.*]] = arith.subi %{{.*}}, %[[IDX]] : index
// CHECK:           %[[MASK:.*]] = vector.create_mask %[[SIZE]] : vector<8xi1>
// CHECK:           %[[WMASK:.*]] = arith.andi %[[MASK]], %{{.*}} : vector<8xi1>
// CHECK:           vector.mask %[[WMASK]] { vector.transfer_write %{{.*}}, %{{.*}}[%[[IDX]]]
func.func @shifted_write(%src: memref<64xf32>, %dst: memref<64xf32>) {
  affine.for %i = 0 to 60 {
    %v = affine.load %src[%i] : memref<64xf32>
    affine.store %v, %dst[%i + 4] : memref<64xf32>
  }
  return
}

// The mask of a dynamic memref uses `memref.dim`. The input has no memref op,
// so the pass must load the memref dialect itself.

// CHECK-LABEL: func.func @dynamic_memref
// CHECK-SAME:    %[[SRC:.*]]: memref<?xf32>
// CHECK:         affine.for %[[IV:.*]] = 0 to 64 step 8
// CHECK:           %[[DIM:.*]] = memref.dim %[[SRC]], %{{.*}} : memref<?xf32>
// CHECK:           %[[SIZE:.*]] = arith.subi %[[DIM]], %[[IV]] : index
// CHECK:           %[[MASK:.*]] = vector.create_mask %[[SIZE]] : vector<8xi1>
// CHECK:           vector.mask %[[MASK]] { vector.transfer_read %[[SRC]][%[[IV]]]
func.func @dynamic_memref(%src: memref<?xf32>, %dst: memref<64xf32>) {
  affine.for %i = 0 to 64 {
    %v = affine.load %src[%i] : memref<?xf32>
    affine.store %v, %dst[%i] : memref<64xf32>
  }
  return
}

// The inner loop is vectorized: only the memref dim it runs over is masked.

// CHECK-LABEL: func.func @memref_2d_vector_1d
// CHECK:         affine.for %[[I:.*]] = 0 to 7
// CHECK:           affine.for %[[J:.*]] = 0 to 100 step 8
// CHECK:             %[[C100:.*]] = arith.constant 100 : index
// CHECK:             %[[RSIZE:.*]] = arith.subi %[[C100]], %[[J]] : index
// CHECK:             %[[RMASK:.*]] = vector.create_mask %[[RSIZE]] : vector<8xi1>
// CHECK:             vector.mask %[[RMASK]] { vector.transfer_read %{{.*}}[%[[I]], %[[J]]]
// CHECK:             %[[C100_1:.*]] = arith.constant 100 : index
// CHECK:             %[[WSIZE:.*]] = arith.subi %[[C100_1]], %[[J]] : index
// CHECK:             %[[WMASK:.*]] = vector.create_mask %[[WSIZE]] : vector<8xi1>
// CHECK:             %[[BOTH:.*]] = arith.andi %[[WMASK]], %{{.*}} : vector<8xi1>
// CHECK:             vector.mask %[[BOTH]] { vector.transfer_write %{{.*}}, %{{.*}}[%[[I]], %[[J]]]
func.func @memref_2d_vector_1d(%src: memref<7x100xf32>, %dst: memref<7x100xf32>) {
  affine.for %i = 0 to 7 {
    affine.for %j = 0 to 100 {
      %v = affine.load %src[%i, %j] : memref<7x100xf32>
      affine.store %v, %dst[%i, %j] : memref<7x100xf32>
    }
  }
  return
}

// The trip count is not known to be a multiple of 8, so the write is also
// masked by what is left of the loop.

// CHECK-LABEL: func.func @partial_last_iteration
// CHECK-SAME:    %{{.*}}: memref<16xf32>, %{{.*}}: memref<16xf32>, %[[N:.*]]: index
// CHECK:         affine.for %[[IV:.*]] = 0 to %[[N]] step 8
// CHECK:           %[[LEFT:.*]] = affine.apply #[[$MAP_LEFT]](%[[IV]])[%[[N]]]
// CHECK:           %[[LMASK:.*]] = vector.create_mask %[[LEFT]] : vector<8xi1>
// CHECK:           %[[C16:.*]] = arith.constant 16 : index
// CHECK:           %[[SIZE:.*]] = arith.subi %[[C16]], %[[IV]] : index
// CHECK:           %[[MMASK:.*]] = vector.create_mask %[[SIZE]] : vector<8xi1>
// CHECK:           %[[MASK:.*]] = arith.andi %[[MMASK]], %[[LMASK]] : vector<8xi1>
// CHECK:           vector.mask %[[MASK]] { vector.transfer_write %{{.*}}, %{{.*}}[%[[IV]]]
func.func @partial_last_iteration(%src: memref<16xf32>, %dst: memref<16xf32>, %n: index) {
  affine.for %i = 0 to %n {
    %v = affine.load %src[%i] : memref<16xf32>
    affine.store %v, %dst[%i] : memref<16xf32>
  }
  return
}

// The trip count is 16 in every tile, so only the memref masks the write.

// CHECK-LABEL: func.func @tile_of_full_iterations
// CHECK:         affine.for %[[II:.*]] = 0 to 64 step 16
// CHECK:           affine.for %[[IV:.*]] = #{{.*}}(%[[II]]) to #{{.*}}(%[[II]]) step 8
// CHECK:             vector.transfer_read
// CHECK:             %[[C64:.*]] = arith.constant 64 : index
// CHECK:             %[[SIZE:.*]] = arith.subi %[[C64]], %[[IV]] : index
// CHECK:             %[[MASK:.*]] = vector.create_mask %[[SIZE]] : vector<8xi1>
// CHECK-NEXT:        vector.mask %[[MASK]] { vector.transfer_write %{{.*}}, %{{.*}}[%[[IV]]]
func.func @tile_of_full_iterations(%src: memref<64xf32>, %dst: memref<64xf32>) {
  affine.for %ii = 0 to 64 step 16 {
    affine.for %i = affine_map<(d0) -> (d0)>(%ii) to affine_map<(d0) -> (d0 + 16)>(%ii) {
      %v = affine.load %src[%i] : memref<64xf32>
      affine.store %v, %dst[%i] : memref<64xf32>
    }
  }
  return
}
