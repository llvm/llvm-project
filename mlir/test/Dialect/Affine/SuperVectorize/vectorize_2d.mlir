// RUN: mlir-opt %s -affine-super-vectorize="virtual-vector-size=4,8" | FileCheck %s -check-prefix=VECT
// RUN: mlir-opt %s -affine-super-vectorize="virtual-vector-size=32,256 test-fastest-varying=1,0" | FileCheck %s

// Permutation maps used in vectorization.
// CHECK-DAG: #[[$map_id1:map[0-9]*]] = affine_map<(d0) -> (d0)>
// CHECK-DAG: #[[$map_proj_d0d1_zerod1:map[0-9]*]] = affine_map<(d0, d1) -> (0, d1)>
// CHECK-DAG: #[[$map_proj_d0d1_d0zero:map[0-9]*]] = affine_map<(d0, d1) -> (d0, 0)>
// VECT-DAG: #[[$map_id1:map[0-9]*]] = affine_map<(d0) -> (d0)>
// VECT-DAG: #[[$map_proj_d0d1_zerod1:map[0-9]*]] = affine_map<(d0, d1) -> (0, d1)>
// VECT-DAG: #[[$map_proj_d0d1_d0zero:map[0-9]*]] = affine_map<(d0, d1) -> (d0, 0)>
// VECT-DAG: #[[$map_left_6:map[0-9]*]] = affine_map<(d0) -> (-d0 + 6)>
// VECT-DAG: #[[$map_left_10:map[0-9]*]] = affine_map<(d0) -> (-d0 + 10)>
// VECT-DAG: #[[$map_left_sym:map[0-9]*]] = affine_map<(d0)[s0] -> (-d0 + s0)>

func.func @vec2d(%A : memref<?x?x?xf32>) {
   %c0 = arith.constant 0 : index
   %c1 = arith.constant 1 : index
   %c2 = arith.constant 2 : index
   %M = memref.dim %A, %c0 : memref<?x?x?xf32>
   %N = memref.dim %A, %c1 : memref<?x?x?xf32>
   %P = memref.dim %A, %c2 : memref<?x?x?xf32>
   // CHECK: for  {{.*}} = 0 to %{{.*}} {
   // CHECK:   for {{.*}} = 0 to %{{.*}} step 32
   // CHECK:     for {{.*}} = 0 to %{{.*}} step 256
   // Example:
   // affine.for %{{.*}} = 0 to %{{.*}} {
   //   affine.for %{{.*}} = 0 to %{{.*}} step 32 {
   //     affine.for %{{.*}} = 0 to %{{.*}} step 256 {
   //       %{{.*}} = "vector.transfer_read"(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) : (memref<?x?x?xf32>, index, index, index) -> vector<32x256xf32>
   affine.for %i0 = 0 to %M {
     affine.for %i1 = 0 to %N {
       affine.for %i2 = 0 to %P {
         %a2 = affine.load %A[%i0, %i1, %i2] : memref<?x?x?xf32>
       }
     }
   }
   // CHECK: for  {{.*}} = 0 to %{{.*}} {
   // CHECK:   for  {{.*}} = 0 to %{{.*}} {
   // CHECK:     for  {{.*}} = 0 to %{{.*}} {
   // For the case: --test-fastest-varying=1 --test-fastest-varying=0 no
   // vectorization happens because of loop nesting order .
   affine.for %i3 = 0 to %M {
     affine.for %i4 = 0 to %N {
       affine.for %i5 = 0 to %P {
         %a5 = affine.load %A[%i4, %i5, %i3] : memref<?x?x?xf32>
       }
     }
   }
   return
}

func.func @vector_add_2d(%M : index, %N : index) -> f32 {
  %A = memref.alloc (%M, %N) : memref<?x?xf32, 0>
  %B = memref.alloc (%M, %N) : memref<?x?xf32, 0>
  %C = memref.alloc (%M, %N) : memref<?x?xf32, 0>
  %f1 = arith.constant 1.0 : f32
  %f2 = arith.constant 2.0 : f32
  affine.for %i0 = 0 to %M {
    affine.for %i1 = 0 to %N {
      // CHECK: [[C1:%.*]] = arith.constant dense<1.000000e+00> : vector<32x256xf32>
      // CHECK: vector.mask %{{.*}} { vector.transfer_write [[C1]], {{.*}} : vector<32x256xf32>, memref<?x?xf32> }
      // non-scoped %f1
      affine.store %f1, %A[%i0, %i1] : memref<?x?xf32, 0>
    }
  }
  affine.for %i2 = 0 to %M {
    affine.for %i3 = 0 to %N {
      // CHECK: [[C3:%.*]] = arith.constant dense<2.000000e+00> : vector<32x256xf32>
      // CHECK: vector.mask %{{.*}} { vector.transfer_write [[C3]], {{.*}} : vector<32x256xf32>, memref<?x?xf32> }
      // non-scoped %f2
      affine.store %f2, %B[%i2, %i3] : memref<?x?xf32, 0>
    }
  }
  affine.for %i4 = 0 to %M {
    affine.for %i5 = 0 to %N {
      // CHECK: [[SPLAT2:%.*]] = arith.constant dense<2.000000e+00> : vector<32x256xf32>
      // CHECK: [[SPLAT1:%.*]] = arith.constant dense<1.000000e+00> : vector<32x256xf32>
      // CHECK: [[A5:%.*]] = vector.mask %{{.*}} { vector.transfer_read %{{.*}}[{{.*}}], %{{.*}} : memref<?x?xf32>, vector<32x256xf32> }
      // CHECK: [[B5:%.*]] = vector.mask %{{.*}} { vector.transfer_read %{{.*}}[{{.*}}], %{{.*}} : memref<?x?xf32>, vector<32x256xf32> }
      // CHECK: [[S5:%.*]] = arith.addf [[A5]], [[B5]] : vector<32x256xf32>
      // CHECK: [[S6:%.*]] = arith.addf [[S5]], [[SPLAT1]] : vector<32x256xf32>
      // CHECK: [[S7:%.*]] = arith.addf [[S5]], [[SPLAT2]] : vector<32x256xf32>
      // CHECK: [[S8:%.*]] = arith.addf [[S7]], [[S6]] : vector<32x256xf32>
      // CHECK: vector.mask %{{.*}} { vector.transfer_write [[S8]], {{.*}} : vector<32x256xf32>, memref<?x?xf32> }
      //
      %a5 = affine.load %A[%i4, %i5] : memref<?x?xf32, 0>
      %b5 = affine.load %B[%i4, %i5] : memref<?x?xf32, 0>
      %s5 = arith.addf %a5, %b5 : f32
      // non-scoped %f1
      %s6 = arith.addf %s5, %f1 : f32
      // non-scoped %f2
      %s7 = arith.addf %s5, %f2 : f32
      // diamond dependency.
      %s8 = arith.addf %s7, %s6 : f32
      affine.store %s8, %C[%i4, %i5] : memref<?x?xf32, 0>
    }
  }
  %c7 = arith.constant 7 : index
  %c42 = arith.constant 42 : index
  %res = affine.load %C[%c7, %c42] : memref<?x?xf32, 0>
  return %res : f32
}

// VECT-LABEL: func @vectorize_matmul
func.func @vectorize_matmul(%arg0: memref<?x?xf32>, %arg1: memref<?x?xf32>, %arg2: memref<?x?xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %M = memref.dim %arg0, %c0 : memref<?x?xf32>
  %K = memref.dim %arg0, %c1 : memref<?x?xf32>
  %N = memref.dim %arg2, %c1 : memref<?x?xf32>
  //      VECT: %[[C0:.*]] = arith.constant 0 : index
  // VECT-NEXT: %[[C1:.*]] = arith.constant 1 : index
  // VECT-NEXT: %[[M:.*]] = memref.dim %{{.*}}, %[[C0]] : memref<?x?xf32>
  // VECT-NEXT: %[[K:.*]] = memref.dim %{{.*}}, %[[C1]] : memref<?x?xf32>
  // VECT-NEXT: %[[N:.*]] = memref.dim %{{.*}}, %[[C1]] : memref<?x?xf32>
  //      VECT: affine.for %[[I0:.*]] = #[[$map_id1]](%[[C0]]) to #[[$map_id1]](%[[M]]) step 4 {
  // VECT-NEXT:   %[[I0_LEFT:.*]] = affine.apply #[[$map_left_sym]](%[[I0]])[%[[M]]]
  // VECT-NEXT:   affine.for %[[I1:.*]] = #[[$map_id1]](%[[C0]]) to #[[$map_id1]](%[[N]]) step 8 {
  // VECT-NEXT:     %[[I1_LEFT:.*]] = affine.apply #[[$map_left_sym]](%[[I1]])[%[[N]]]
  // VECT-NEXT:     %[[VC0:.*]] = arith.constant dense<0.000000e+00> : vector<4x8xf32>
  // VECT-NEXT:     %[[TRIP_MASK:.*]] = vector.create_mask %[[I0_LEFT]], %[[I1_LEFT]] : vector<4x8xi1>
  //      VECT:     %[[MASK:.*]] = arith.andi %{{.*}}, %[[TRIP_MASK]] : vector<4x8xi1>
  // VECT-NEXT:     vector.mask %[[MASK]] { vector.transfer_write %[[VC0]], %{{.*}}[%[[I0]], %[[I1]]] {in_bounds = [true, true]} : vector<4x8xf32>, memref<?x?xf32> }
  affine.for %i0 = affine_map<(d0) -> (d0)>(%c0) to affine_map<(d0) -> (d0)>(%M) {
    affine.for %i1 = affine_map<(d0) -> (d0)>(%c0) to affine_map<(d0) -> (d0)>(%N) {
      %cst = arith.constant 0.000000e+00 : f32
      affine.store %cst, %arg2[%i0, %i1] : memref<?x?xf32>
    }
  }
  //      VECT:  affine.for %[[I2:.*]] = #[[$map_id1]](%[[C0]]) to #[[$map_id1]](%[[M]]) step 4 {
  //      VECT:    affine.for %[[I3:.*]] = #[[$map_id1]](%[[C0]]) to #[[$map_id1]](%[[N]]) step 8 {
  //      VECT:      affine.for %[[I4:.*]] = #[[$map_id1]](%[[C0]]) to #[[$map_id1]](%[[K]]) {
  //      VECT:        %[[A:.*]] = vector.mask %{{.*}} { vector.transfer_read %{{.*}}[%[[I4]], %[[I3]]], %{{.*}} {in_bounds = [true, true], permutation_map = #[[$map_proj_d0d1_zerod1]]} : memref<?x?xf32>, vector<4x8xf32> }
  //      VECT:        %[[B:.*]] = vector.mask %{{.*}} { vector.transfer_read %{{.*}}[%[[I2]], %[[I4]]], %{{.*}} {in_bounds = [true, true], permutation_map = #[[$map_proj_d0d1_d0zero]]} : memref<?x?xf32>, vector<4x8xf32> }
  // VECT-NEXT:        %[[C:.*]] = arith.mulf %[[B]], %[[A]] : vector<4x8xf32>
  //      VECT:        %[[D:.*]] = vector.mask %{{.*}} { vector.transfer_read %{{.*}}[%[[I2]], %[[I3]]], %{{.*}} : memref<?x?xf32>, vector<4x8xf32> }
  // VECT-NEXT:        %[[E:.*]] = arith.addf %[[D]], %[[C]] : vector<4x8xf32>
  //      VECT:        vector.mask %{{.*}} { vector.transfer_write %[[E]], %{{.*}}[%[[I2]], %[[I3]]] {in_bounds = [true, true]} : vector<4x8xf32>, memref<?x?xf32> }
  affine.for %i2 = affine_map<(d0) -> (d0)>(%c0) to affine_map<(d0) -> (d0)>(%M) {
    affine.for %i3 = affine_map<(d0) -> (d0)>(%c0) to affine_map<(d0) -> (d0)>(%N) {
      affine.for %i4 = affine_map<(d0) -> (d0)>(%c0) to affine_map<(d0) -> (d0)>(%K) {
        %6 = affine.load %arg1[%i4, %i3] : memref<?x?xf32>
        %7 = affine.load %arg0[%i2, %i4] : memref<?x?xf32>
        %8 = arith.mulf %7, %6 : f32
        %9 = affine.load %arg2[%i2, %i3] : memref<?x?xf32>
        %10 = arith.addf %9, %8 : f32
        affine.store %10, %arg2[%i2, %i3] : memref<?x?xf32>
      }
    }
  }
  return
}

// Only the inner loop ends in a partial iteration, so the outer vector dim
// keeps all its lanes.

// VECT-LABEL: func @store_one_partial_loop
//       VECT:   affine.for %[[I:.*]] = 0 to 8 step 4 {
//  VECT-NEXT:     affine.for %[[J:.*]] = 0 to 10 step 8 {
//  VECT-NEXT:       %[[JLEFT:.*]] = affine.apply #[[$map_left_10]](%[[J]])
//  VECT-NEXT:       %[[C4:.*]] = arith.constant 4 : index
//  VECT-NEXT:       %[[LMASK:.*]] = vector.create_mask %[[C4]], %[[JLEFT]] : vector<4x8xi1>
//       VECT:       %[[MASK:.*]] = arith.andi %{{.*}}, %[[LMASK]] : vector<4x8xi1>
//       VECT:       vector.mask %[[MASK]] { vector.transfer_write %{{.*}}, %{{.*}}[%[[I]], %[[J]]]
func.func @store_one_partial_loop(%A: memref<8x10xf32>, %f: f32) {
  affine.for %i = 0 to 8 {
    affine.for %j = 0 to 10 {
      affine.store %f, %A[%i, %j] : memref<8x10xf32>
    }
  }
  return
}

// The two writes have different permutation maps but share what is left of
// each loop.

// VECT-LABEL: func @two_stores_partial_last_iteration
//       VECT:   affine.for %[[I:.*]] = 0 to 6 step 4 {
//  VECT-NEXT:     %[[ILEFT:.*]] = affine.apply #[[$map_left_6]](%[[I]])
//  VECT-NEXT:     affine.for %[[J:.*]] = 0 to 10 step 8 {
//  VECT-NEXT:       %[[JLEFT:.*]] = affine.apply #[[$map_left_10]](%[[J]])
//  VECT-NEXT:       %[[LMASK_A:.*]] = vector.create_mask %[[ILEFT]], %[[JLEFT]] : vector<4x8xi1>
//       VECT:       %[[MASK_A:.*]] = arith.andi %{{.*}}, %[[LMASK_A]] : vector<4x8xi1>
//       VECT:       vector.mask %[[MASK_A]] { vector.transfer_write %{{.*}}, %{{.*}}[%[[I]], %[[J]]]
//       VECT:       %[[LMASK_C:.*]] = vector.create_mask %[[ILEFT]], %[[JLEFT]] : vector<4x8xi1>
//       VECT:       %[[MASK_C:.*]] = arith.andi %{{.*}}, %[[LMASK_C]] : vector<4x8xi1>
//       VECT:       vector.mask %[[MASK_C]] { vector.transfer_write %{{.*}}, %{{.*}}[%{{.*}}, %[[I]], %[[J]]]
func.func @two_stores_partial_last_iteration(%A: memref<8x16xf32>, %C: memref<2x8x16xf32>, %f: f32) {
  %c1 = arith.constant 1 : index
  affine.for %i = 0 to 6 {
    affine.for %j = 0 to 10 {
      affine.store %f, %A[%i, %j] : memref<8x16xf32>
      affine.store %f, %C[%c1, %i, %j] : memref<2x8x16xf32>
    }
  }
  return
}
