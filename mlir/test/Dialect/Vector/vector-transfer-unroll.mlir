// RUN: mlir-opt %s -test-vector-transfer-unrolling-patterns --split-input-file | FileCheck %s --check-prefixes=ALL,CHECK
// RUN: mlir-opt %s -test-vector-transfer-unrolling-patterns=reverse-unroll-order --split-input-file | FileCheck %s --check-prefixes=ALL,ORDER

// ALL-LABEL:   func @transfer_read_unroll
// CHECK-DAG:     %[[C2:.*]] = arith.constant 2 : index
// CHECK-DAG:     %[[C0:.*]] = arith.constant 0 : index
// CHECK:         %[[VTR0:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C0]]], %{{.*}} : memref<4x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC0:.*]] = vector.insert_strided_slice %[[VTR0]], %{{.*}} offsets = [0, 0], strides = [1, 1] : vector<2x2xf32> into vector<4x4xf32>
// CHECK-NEXT:    %[[VTR1:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C2]]], %{{.*}} : memref<4x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC1:.*]] = vector.insert_strided_slice %[[VTR1]], %[[VEC0]] offsets = [0, 2], strides = [1, 1] : vector<2x2xf32> into vector<4x4xf32>
// CHECK-NEXT:    %[[VTR2:.*]] = vector.transfer_read {{.*}}[%[[C2]], %[[C0]]], %{{.*}} : memref<4x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC2:.*]] = vector.insert_strided_slice %[[VTR2]], %[[VEC1]] offsets = [2, 0], strides = [1, 1] : vector<2x2xf32> into vector<4x4xf32>
// CHECK-NEXT:    %[[VTR3:.*]] = vector.transfer_read {{.*}}[%[[C2]], %[[C2]]], %{{.*}} : memref<4x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC3:.*]] = vector.insert_strided_slice %[[VTR3]], %[[VEC2]] offsets = [2, 2], strides = [1, 1] : vector<2x2xf32> into vector<4x4xf32>
// CHECK-NEXT:    return %[[VEC3]] : vector<4x4xf32>

// ORDER-DAG:     %[[C2:.*]] = arith.constant 2 : index
// ORDER-DAG:     %[[C0:.*]] = arith.constant 0 : index
// ORDER:         %[[VTR0:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C0]]], %{{.*}} : memref<4x4xf32>, vector<2x2xf32>
// ORDER-NEXT:    %[[VEC0:.*]] = vector.insert_strided_slice %[[VTR0]], %{{.*}} offsets = [0, 0], strides = [1, 1] : vector<2x2xf32> into vector<4x4xf32>
// ORDER-NEXT:    %[[VTR1:.*]] = vector.transfer_read {{.*}}[%[[C2]], %[[C0]]], %{{.*}} : memref<4x4xf32>, vector<2x2xf32>
// ORDER-NEXT:    %[[VEC1:.*]] = vector.insert_strided_slice %[[VTR1]], %[[VEC0]] offsets = [2, 0], strides = [1, 1] : vector<2x2xf32> into vector<4x4xf32>
// ORDER-NEXT:    %[[VTR2:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C2]]], %{{.*}} : memref<4x4xf32>, vector<2x2xf32>
// ORDER-NEXT:    %[[VEC2:.*]] = vector.insert_strided_slice %[[VTR2]], %[[VEC1]] offsets = [0, 2], strides = [1, 1] : vector<2x2xf32> into vector<4x4xf32>
// ORDER-NEXT:    %[[VTR3:.*]] = vector.transfer_read {{.*}}[%[[C2]], %[[C2]]], %{{.*}} : memref<4x4xf32>, vector<2x2xf32>
// ORDER-NEXT:    %[[VEC3:.*]] = vector.insert_strided_slice %[[VTR3]], %[[VEC2]] offsets = [2, 2], strides = [1, 1] : vector<2x2xf32> into vector<4x4xf32>
// ORDER-NEXT:    return %[[VEC3]] : vector<4x4xf32>

func.func @transfer_read_unroll(%mem : memref<4x4xf32>) -> vector<4x4xf32> {
  %c0 = arith.constant 0 : index
  %cf0 = arith.constant 0.0 : f32
  %res = vector.transfer_read %mem[%c0, %c0], %cf0 : memref<4x4xf32>, vector<4x4xf32>
  return %res : vector<4x4xf32>
}

// -----

// Only a scalable trailing dim is supported. The target shape keeps it whole,
// so only the leading dim is unrolled and the tiles stay scalable.

// ALL-LABEL:   func @transfer_read_unroll_scalable
//   ALL-DAG:     %[[C2:.*]] = arith.constant 2 : index
//   ALL-DAG:     %[[C0:.*]] = arith.constant 0 : index
//       ALL:     %[[VTR0:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C0]]], %{{.*}} : memref<4x?xf32>, vector<2x[2]xf32>
//  ALL-NEXT:     %[[VEC0:.*]] = vector.insert_strided_slice %[[VTR0]], %{{.*}} offsets = [0, 0], strides = [1, 1] : vector<2x[2]xf32> into vector<4x[2]xf32>
//  ALL-NEXT:     %[[VTR1:.*]] = vector.transfer_read {{.*}}[%[[C2]], %[[C0]]], %{{.*}} : memref<4x?xf32>, vector<2x[2]xf32>
//  ALL-NEXT:     %[[VEC1:.*]] = vector.insert_strided_slice %[[VTR1]], %[[VEC0]] offsets = [2, 0], strides = [1, 1] : vector<2x[2]xf32> into vector<4x[2]xf32>
//  ALL-NEXT:     return %[[VEC1]] : vector<4x[2]xf32>
func.func @transfer_read_unroll_scalable(%mem : memref<4x?xf32>) -> vector<4x[2]xf32> {
  %c0 = arith.constant 0 : index
  %cf0 = arith.constant 0.0 : f32
  %res = vector.transfer_read %mem[%c0, %c0], %cf0 : memref<4x?xf32>, vector<4x[2]xf32>
  return %res : vector<4x[2]xf32>
}

// -----

// Not supported: the target shape would split the scalable dim.

// ALL-LABEL:   func @negative_transfer_read_unroll_scalable_split
//       ALL:     %[[RES:.*]] = vector.transfer_read {{.*}} : memref<4x?xf32>, vector<4x[4]xf32>
//  ALL-NEXT:     return %[[RES]]
func.func @negative_transfer_read_unroll_scalable_split(%mem : memref<4x?xf32>) -> vector<4x[4]xf32> {
  %c0 = arith.constant 0 : index
  %cf0 = arith.constant 0.0 : f32
  %res = vector.transfer_read %mem[%c0, %c0], %cf0 : memref<4x?xf32>, vector<4x[4]xf32>
  return %res : vector<4x[4]xf32>
}

// -----

// Not supported: only a scalable trailing dim is.

// ALL-LABEL:   func @negative_transfer_read_unroll_scalable_leading
//       ALL:     %[[RES:.*]] = vector.transfer_read {{.*}} : memref<?x4xf32>, vector<[2]x4xf32>
//  ALL-NEXT:     return %[[RES]]
func.func @negative_transfer_read_unroll_scalable_leading(%mem : memref<?x4xf32>) -> vector<[2]x4xf32> {
  %c0 = arith.constant 0 : index
  %cf0 = arith.constant 0.0 : f32
  %res = vector.transfer_read %mem[%c0, %c0], %cf0 : memref<?x4xf32>, vector<[2]x4xf32>
  return %res : vector<[2]x4xf32>
}

// -----

// ALL-LABEL:   func @transfer_write_unroll
// CHECK-DAG:     %[[C2:.*]] = arith.constant 2 : index
// CHECK-DAG:     %[[C0:.*]] = arith.constant 0 : index
// CHECK:         %[[S0:.*]] = vector.extract_strided_slice %{{.*}} offsets = [0, 0], sizes = [2, 2], strides = [1, 1] : vector<4x4xf32> to vector<2x2xf32>
// CHECK-NEXT:    vector.transfer_write %[[S0]], {{.*}}[%[[C0]], %[[C0]]] {{.*}} : vector<2x2xf32>, memref<4x4xf32>
// CHECK-NEXT:    %[[S1:.*]] = vector.extract_strided_slice %{{.*}} offsets = [0, 2], sizes = [2, 2], strides = [1, 1] : vector<4x4xf32> to vector<2x2xf32>
// CHECK-NEXT:    vector.transfer_write %[[S1]], {{.*}}[%[[C0]], %[[C2]]] {{.*}} : vector<2x2xf32>, memref<4x4xf32>
// CHECK-NEXT:    %[[S2:.*]] = vector.extract_strided_slice %{{.*}} offsets = [2, 0], sizes = [2, 2], strides = [1, 1] : vector<4x4xf32> to vector<2x2xf32>
// CHECK-NEXT:    vector.transfer_write %[[S2]], {{.*}}[%[[C2]], %[[C0]]] {{.*}} : vector<2x2xf32>, memref<4x4xf32>
// CHECK-NEXT:    %[[S3:.*]] = vector.extract_strided_slice %{{.*}} offsets = [2, 2], sizes = [2, 2], strides = [1, 1] : vector<4x4xf32> to vector<2x2xf32>
// CHECK-NEXT:    vector.transfer_write %[[S3]], {{.*}}[%[[C2]], %[[C2]]] {{.*}} : vector<2x2xf32>, memref<4x4xf32>
// CHECK-NEXT:    return

// ORDER-DAG:     %[[C2:.*]] = arith.constant 2 : index
// ORDER-DAG:     %[[C0:.*]] = arith.constant 0 : index
// ORDER:         %[[S0:.*]] = vector.extract_strided_slice %{{.*}} offsets = [0, 0], sizes = [2, 2], strides = [1, 1] : vector<4x4xf32> to vector<2x2xf32>
// ORDER-NEXT:    vector.transfer_write %[[S0]], {{.*}}[%[[C0]], %[[C0]]] {{.*}} : vector<2x2xf32>, memref<4x4xf32>
// ORDER-NEXT:    %[[S1:.*]] = vector.extract_strided_slice %{{.*}} offsets = [2, 0], sizes = [2, 2], strides = [1, 1] : vector<4x4xf32> to vector<2x2xf32>
// ORDER-NEXT:    vector.transfer_write %[[S1]], {{.*}}[%[[C2]], %[[C0]]] {{.*}} : vector<2x2xf32>, memref<4x4xf32>
// ORDER-NEXT:    %[[S2:.*]] = vector.extract_strided_slice %{{.*}} offsets = [0, 2], sizes = [2, 2], strides = [1, 1] : vector<4x4xf32> to vector<2x2xf32>
// ORDER-NEXT:    vector.transfer_write %[[S2]], {{.*}}[%[[C0]], %[[C2]]] {{.*}} : vector<2x2xf32>, memref<4x4xf32>
// ORDER-NEXT:    %[[S3:.*]] = vector.extract_strided_slice %{{.*}} offsets = [2, 2], sizes = [2, 2], strides = [1, 1] : vector<4x4xf32> to vector<2x2xf32>
// ORDER-NEXT:    vector.transfer_write %[[S3]], {{.*}}[%[[C2]], %[[C2]]] {{.*}} : vector<2x2xf32>, memref<4x4xf32>
// ORDER-NEXT:    return

func.func @transfer_write_unroll(%mem : memref<4x4xf32>, %vec : vector<4x4xf32>) {
  %c0 = arith.constant 0 : index
  vector.transfer_write %vec, %mem[%c0, %c0] : vector<4x4xf32>, memref<4x4xf32>
  return
}

// -----

// ALL-LABEL:   func @transfer_write_unroll_scalable
//   ALL-DAG:     %[[C2:.*]] = arith.constant 2 : index
//   ALL-DAG:     %[[C0:.*]] = arith.constant 0 : index
//       ALL:     %[[S0:.*]] = vector.extract_strided_slice %{{.*}} offsets = [0, 0], sizes = [2, 2], strides = [1, 1] : vector<4x[2]xf32> to vector<2x[2]xf32>
//  ALL-NEXT:     vector.transfer_write %[[S0]], {{.*}}[%[[C0]], %[[C0]]] {{.*}} : vector<2x[2]xf32>, memref<4x?xf32>
//  ALL-NEXT:     %[[S1:.*]] = vector.extract_strided_slice %{{.*}} offsets = [2, 0], sizes = [2, 2], strides = [1, 1] : vector<4x[2]xf32> to vector<2x[2]xf32>
//  ALL-NEXT:     vector.transfer_write %[[S1]], {{.*}}[%[[C2]], %[[C0]]] {{.*}} : vector<2x[2]xf32>, memref<4x?xf32>
//  ALL-NEXT:     return
func.func @transfer_write_unroll_scalable(%mem : memref<4x?xf32>, %vec : vector<4x[2]xf32>) {
  %c0 = arith.constant 0 : index
  vector.transfer_write %vec, %mem[%c0, %c0] : vector<4x[2]xf32>, memref<4x?xf32>
  return
}

// -----

// ALL-LABEL:   func @negative_transfer_write_unroll_scalable_split
//       ALL:     vector.transfer_write {{.*}} : vector<4x[4]xf32>, memref<4x?xf32>
//  ALL-NEXT:     return
func.func @negative_transfer_write_unroll_scalable_split(%mem : memref<4x?xf32>, %vec : vector<4x[4]xf32>) {
  %c0 = arith.constant 0 : index
  vector.transfer_write %vec, %mem[%c0, %c0] : vector<4x[4]xf32>, memref<4x?xf32>
  return
}

// -----

// ALL-LABEL:   func @negative_transfer_write_unroll_scalable_leading
//       ALL:     vector.transfer_write {{.*}} : vector<[2]x4xf32>, memref<?x4xf32>
//  ALL-NEXT:     return
func.func @negative_transfer_write_unroll_scalable_leading(%mem : memref<?x4xf32>, %vec : vector<[2]x4xf32>) {
  %c0 = arith.constant 0 : index
  vector.transfer_write %vec, %mem[%c0, %c0] : vector<[2]x4xf32>, memref<?x4xf32>
  return
}

// -----

// Ensure that cases with mismatched target and source shape ranks
// do not lead to a crash.
// Note: The vector unrolling target shape in `test-vector-transfer-unrolling-patterns`
// is currently hard-coded to [2, 2].

// ALL-LABEL: func @negative_transfer_read
//       ALL:   vector.transfer_read
//   ALL-NOT:   vector.insert_strided_slice
//       ALL:   return
func.func @negative_transfer_read(%t: tensor<2x2x2xi32>) -> vector<2x2x2xi32> {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0 : i32
  %x = vector.transfer_read %t[%c0, %c0, %c0], %pad {in_bounds = [true, true, true]} : tensor<2x2x2xi32>, vector<2x2x2xi32>
  return %x : vector<2x2x2xi32>
}

// -----

// ALL-LABEL: func @negative_transfer_write
//   ALL-NOT:   vector.extract_strided_slice
//       ALL:   vector.transfer_write
//       ALL:   return
func.func @negative_transfer_write(%vec: vector<6x34x62xi8>) {
  %c0 = arith.constant 0 : index
  %alloc = memref.alloc() : memref<6x34x62xi8>
  vector.transfer_write %vec, %alloc[%c0, %c0, %c0]: vector<6x34x62xi8>, memref<6x34x62xi8>
  return
}

// -----

// ALL-LABEL:   func @transfer_readwrite_unroll
// CHECK-DAG:     %[[C2:.*]] = arith.constant 2 : index
// CHECK-DAG:     %[[C0:.*]] = arith.constant 0 : index
// CHECK:         %[[VTR0:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C0]]], %{{.*}} : memref<4x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VTR1:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C2]]], %{{.*}} : memref<4x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VTR2:.*]] = vector.transfer_read {{.*}}[%[[C2]], %[[C0]]], %{{.*}} : memref<4x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VTR3:.*]] = vector.transfer_read {{.*}}[%[[C2]], %[[C2]]], %{{.*}} : memref<4x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    vector.transfer_write %[[VTR0]], {{.*}}[%[[C0]], %[[C0]]] {{.*}} : vector<2x2xf32>, memref<4x4xf32>
// CHECK-NEXT:    vector.transfer_write %[[VTR1]], {{.*}}[%[[C0]], %[[C2]]] {{.*}} : vector<2x2xf32>, memref<4x4xf32>
// CHECK-NEXT:    vector.transfer_write %[[VTR2]], {{.*}}[%[[C2]], %[[C0]]] {{.*}} : vector<2x2xf32>, memref<4x4xf32>
// CHECK-NEXT:    vector.transfer_write %[[VTR3]], {{.*}}[%[[C2]], %[[C2]]] {{.*}} : vector<2x2xf32>, memref<4x4xf32>
// CHECK-NEXT:    return

func.func @transfer_readwrite_unroll(%mem : memref<4x4xf32>) {
  %c0 = arith.constant 0 : index
  %cf0 = arith.constant 0.0 : f32
  %0 = vector.transfer_read %mem[%c0, %c0], %cf0 : memref<4x4xf32>, vector<4x4xf32>
  vector.transfer_write %0, %mem[%c0, %c0] : vector<4x4xf32>, memref<4x4xf32>
  return
}

// -----

// TargetShape is [2x2]
// ALL-LABEL:   func @transfer_readwrite_unroll_scalable
//   ALL-DAG:     %[[C2:.*]] = arith.constant 2 : index
//   ALL-DAG:     %[[C0:.*]] = arith.constant 0 : index
//       ALL:     %[[VTR0:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C0]]], %{{.*}} : memref<4x?xf32>, vector<2x[2]xf32>
//  ALL-NEXT:     %[[VTR1:.*]] = vector.transfer_read {{.*}}[%[[C2]], %[[C0]]], %{{.*}} : memref<4x?xf32>, vector<2x[2]xf32>
//  ALL-NEXT:     vector.transfer_write %[[VTR0]], {{.*}}[%[[C0]], %[[C0]]] {{.*}} : vector<2x[2]xf32>, memref<4x?xf32>
//  ALL-NEXT:     vector.transfer_write %[[VTR1]], {{.*}}[%[[C2]], %[[C0]]] {{.*}} : vector<2x[2]xf32>, memref<4x?xf32>
//  ALL-NEXT:     return
func.func @transfer_readwrite_unroll_scalable(%mem : memref<4x?xf32>) {
  %c0 = arith.constant 0 : index
  %cf0 = arith.constant 0.0 : f32
  %0 = vector.transfer_read %mem[%c0, %c0], %cf0 : memref<4x?xf32>, vector<4x[2]xf32>
  vector.transfer_write %0, %mem[%c0, %c0] : vector<4x[2]xf32>, memref<4x?xf32>
  return
}

// -----

// ALL-LABEL:   func @transfer_read_unroll_tensor
// CHECK-DAG:     %[[C2:.*]] = arith.constant 2 : index
// CHECK-DAG:     %[[C0:.*]] = arith.constant 0 : index
// CHECK:         %[[VTR0:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C0]]], %{{.*}} : tensor<4x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC0:.*]] = vector.insert_strided_slice %[[VTR0]], %{{.*}} offsets = [0, 0], strides = [1, 1] : vector<2x2xf32> into vector<4x4xf32>
// CHECK-NEXT:    %[[VTR1:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C2]]], %{{.*}} : tensor<4x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC1:.*]] = vector.insert_strided_slice %[[VTR1]], %[[VEC0]] offsets = [0, 2], strides = [1, 1] : vector<2x2xf32> into vector<4x4xf32>
// CHECK-NEXT:    %[[VTR2:.*]] = vector.transfer_read {{.*}}[%[[C2]], %[[C0]]], %{{.*}} : tensor<4x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC2:.*]] = vector.insert_strided_slice %[[VTR2]], %[[VEC1]] offsets = [2, 0], strides = [1, 1] : vector<2x2xf32> into vector<4x4xf32>
// CHECK-NEXT:    %[[VTR3:.*]] = vector.transfer_read {{.*}}[%[[C2]], %[[C2]]], %{{.*}} : tensor<4x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC3:.*]] = vector.insert_strided_slice %[[VTR3]], %[[VEC2]] offsets = [2, 2], strides = [1, 1] : vector<2x2xf32> into vector<4x4xf32>
// CHECK-NEXT:    return %[[VEC3]] : vector<4x4xf32>

func.func @transfer_read_unroll_tensor(%arg0 : tensor<4x4xf32>) -> vector<4x4xf32> {
  %c0 = arith.constant 0 : index
  %cf0 = arith.constant 0.0 : f32
  %res = vector.transfer_read %arg0[%c0, %c0], %cf0 : tensor<4x4xf32>, vector<4x4xf32>
  return %res : vector<4x4xf32>
}

// -----

// ALL-LABEL:   func @transfer_write_unroll_tensor
// CHECK-DAG:     %[[C2:.*]] = arith.constant 2 : index
// CHECK-DAG:     %[[C0:.*]] = arith.constant 0 : index
// CHECK:         %[[S0:.*]] = vector.extract_strided_slice %{{.*}} offsets = [0, 0], sizes = [2, 2], strides = [1, 1] : vector<4x4xf32> to vector<2x2xf32>
// CHECK-NEXT:    %[[VTW0:.*]] = vector.transfer_write %[[S0]], {{.*}}[%[[C0]], %[[C0]]] {{.*}} : vector<2x2xf32>, tensor<4x4xf32>
// CHECK-NEXT:    %[[S1:.*]] = vector.extract_strided_slice %{{.*}} offsets = [0, 2], sizes = [2, 2], strides = [1, 1] : vector<4x4xf32> to vector<2x2xf32>
// CHECK-NEXT:    %[[VTW1:.*]] = vector.transfer_write %[[S1]], %[[VTW0]][%[[C0]], %[[C2]]] {{.*}} : vector<2x2xf32>, tensor<4x4xf32>
// CHECK-NEXT:    %[[S2:.*]] = vector.extract_strided_slice %{{.*}} offsets = [2, 0], sizes = [2, 2], strides = [1, 1] : vector<4x4xf32> to vector<2x2xf32>
// CHECK-NEXT:    %[[VTW2:.*]] = vector.transfer_write %[[S2]], %[[VTW1]][%[[C2]], %[[C0]]] {{.*}} : vector<2x2xf32>, tensor<4x4xf32>
// CHECK-NEXT:    %[[S3:.*]] = vector.extract_strided_slice %{{.*}} offsets = [2, 2], sizes = [2, 2], strides = [1, 1] : vector<4x4xf32> to vector<2x2xf32>
// CHECK-NEXT:    %[[VTW3:.*]] = vector.transfer_write %[[S3]], %[[VTW2]][%[[C2]], %[[C2]]] {{.*}} : vector<2x2xf32>, tensor<4x4xf32>
// CHECK-NEXT:    return %[[VTW3]] : tensor<4x4xf32>

func.func @transfer_write_unroll_tensor(%arg0 : tensor<4x4xf32>,
  %vec : vector<4x4xf32>) -> tensor<4x4xf32> {
  %c0 = arith.constant 0 : index
  %res = vector.transfer_write %vec, %arg0[%c0, %c0] :
    vector<4x4xf32>, tensor<4x4xf32>
  return %res: tensor<4x4xf32>
}

// -----

// With a tensor, each tile's transfer_write returns the updated tensor, which
// becomes the destination of the next tile.

// TargetShape is [2x2]
// ALL-LABEL:   func @transfer_write_unroll_tensor_scalable
//   ALL-DAG:     %[[C2:.*]] = arith.constant 2 : index
//   ALL-DAG:     %[[C0:.*]] = arith.constant 0 : index
//       ALL:     %[[S0:.*]] = vector.extract_strided_slice %{{.*}} offsets = [0, 0], sizes = [2, 2], strides = [1, 1] : vector<4x[2]xf32> to vector<2x[2]xf32>
//  ALL-NEXT:     %[[VTW0:.*]] = vector.transfer_write %[[S0]], %{{.*}}[%[[C0]], %[[C0]]] {{.*}} : vector<2x[2]xf32>, tensor<4x?xf32>
//  ALL-NEXT:     %[[S1:.*]] = vector.extract_strided_slice %{{.*}} offsets = [2, 0], sizes = [2, 2], strides = [1, 1] : vector<4x[2]xf32> to vector<2x[2]xf32>
//  ALL-NEXT:     %[[VTW1:.*]] = vector.transfer_write %[[S1]], %[[VTW0]][%[[C2]], %[[C0]]] {{.*}} : vector<2x[2]xf32>, tensor<4x?xf32>
//  ALL-NEXT:     return %[[VTW1]] : tensor<4x?xf32>
func.func @transfer_write_unroll_tensor_scalable(%arg0 : tensor<4x?xf32>,
  %vec : vector<4x[2]xf32>) -> tensor<4x?xf32> {
  %c0 = arith.constant 0 : index
  %res = vector.transfer_write %vec, %arg0[%c0, %c0] :
    vector<4x[2]xf32>, tensor<4x?xf32>
  return %res: tensor<4x?xf32>
}

// -----

// ALL-LABEL:   func @transfer_readwrite_unroll_tensor
// CHECK-DAG:     %[[C2:.*]] = arith.constant 2 : index
// CHECK-DAG:     %[[C0:.*]] = arith.constant 0 : index
// CHECK:         %[[VTR0:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C0]]], %{{.*}} : tensor<4x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VTR1:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C2]]], %{{.*}} : tensor<4x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VTR2:.*]] = vector.transfer_read {{.*}}[%[[C2]], %[[C0]]], %{{.*}} : tensor<4x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VTR3:.*]] = vector.transfer_read {{.*}}[%[[C2]], %[[C2]]], %{{.*}} : tensor<4x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VTW0:.*]] = vector.transfer_write %[[VTR0]], {{.*}}[%[[C0]], %[[C0]]] {{.*}} : vector<2x2xf32>, tensor<4x4xf32>
// CHECK-NEXT:    %[[VTW1:.*]] = vector.transfer_write %[[VTR1]], %[[VTW0]][%[[C0]], %[[C2]]] {{.*}} : vector<2x2xf32>, tensor<4x4xf32>
// CHECK-NEXT:    %[[VTW2:.*]] = vector.transfer_write %[[VTR2]], %[[VTW1]][%[[C2]], %[[C0]]] {{.*}} : vector<2x2xf32>, tensor<4x4xf32>
// CHECK-NEXT:    %[[VTW3:.*]] = vector.transfer_write %[[VTR3]], %[[VTW2]][%[[C2]], %[[C2]]] {{.*}} : vector<2x2xf32>, tensor<4x4xf32>
// CHECK-NEXT:    return %[[VTW3]] : tensor<4x4xf32>

func.func @transfer_readwrite_unroll_tensor(%arg0 : tensor<4x4xf32>, %arg1 : tensor<4x4xf32>) ->
  tensor<4x4xf32> {
  %c0 = arith.constant 0 : index
  %cf0 = arith.constant 0.0 : f32
  %0 = vector.transfer_read %arg0[%c0, %c0], %cf0 : tensor<4x4xf32>, vector<4x4xf32>
  %res = vector.transfer_write %0, %arg1[%c0, %c0] : vector<4x4xf32>, tensor<4x4xf32>
  return %res: tensor<4x4xf32>
}

// -----

// ALL-LABEL:   func @transfer_read_unroll_permutation
// CHECK-DAG:     %[[C4:.*]] = arith.constant 4 : index
// CHECK-DAG:     %[[C2:.*]] = arith.constant 2 : index
// CHECK-DAG:     %[[C0:.*]] = arith.constant 0 : index
// CHECK:         %[[VTR0:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C0]]], %{{.*}} : memref<6x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC0:.*]] = vector.insert_strided_slice %[[VTR0]], %{{.*}} offsets = [0, 0], strides = [1, 1] : vector<2x2xf32> into vector<4x6xf32>
// CHECK-NEXT:    %[[VTR1:.*]] = vector.transfer_read {{.*}}[%[[C2]], %[[C0]]], %{{.*}} : memref<6x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC1:.*]] = vector.insert_strided_slice %[[VTR1]], %[[VEC0]] offsets = [0, 2], strides = [1, 1] : vector<2x2xf32> into vector<4x6xf32>
// CHECK-NEXT:    %[[VTR2:.*]] = vector.transfer_read {{.*}}[%[[C4]], %[[C0]]], %{{.*}} : memref<6x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC2:.*]] = vector.insert_strided_slice %[[VTR2]], %[[VEC1]] offsets = [0, 4], strides = [1, 1] : vector<2x2xf32> into vector<4x6xf32>
// CHECK-NEXT:    %[[VTR3:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C2]]], %{{.*}} : memref<6x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC3:.*]] = vector.insert_strided_slice %[[VTR3]], %[[VEC2]] offsets = [2, 0], strides = [1, 1] : vector<2x2xf32> into vector<4x6xf32>
// CHECK-NEXT:    %[[VTR4:.*]] = vector.transfer_read {{.*}}[%[[C2]], %[[C2]]], %{{.*}} : memref<6x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC4:.*]] = vector.insert_strided_slice %[[VTR4]], %[[VEC3]] offsets = [2, 2], strides = [1, 1] : vector<2x2xf32> into vector<4x6xf32>
// CHECK-NEXT:    %[[VTR5:.*]] = vector.transfer_read {{.*}}[%[[C4]], %[[C2]]], %{{.*}} : memref<6x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC5:.*]] = vector.insert_strided_slice %[[VTR5]], %[[VEC4]] offsets = [2, 4], strides = [1, 1] : vector<2x2xf32> into vector<4x6xf32>
// CHECK-NEXT:    return %[[VEC5]] : vector<4x6xf32>
#map0 = affine_map<(d0, d1) -> (d1, d0)>
func.func @transfer_read_unroll_permutation(%mem : memref<6x4xf32>) -> vector<4x6xf32> {
  %c0 = arith.constant 0 : index
  %cf0 = arith.constant 0.0 : f32
  %res = vector.transfer_read %mem[%c0, %c0], %cf0 {permutation_map = #map0} : memref<6x4xf32>, vector<4x6xf32>
  return %res : vector<4x6xf32>
}

// -----

// The map transposes the dims: the scalable vector dim 1 reads the dynamic
// memref dim 0, so the unrolled vector dim 0 advances the memref dim 1 index.

// TargetShape is [2x2]
// ALL-LABEL:   func @transfer_read_unroll_permutation_scalable
//   ALL-DAG:     %[[C2:.*]] = arith.constant 2 : index
//   ALL-DAG:     %[[C0:.*]] = arith.constant 0 : index
//       ALL:     %[[VTR0:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C0]]], %{{.*}} : memref<?x4xf32>, vector<2x[2]xf32>
//  ALL-NEXT:     %[[VEC0:.*]] = vector.insert_strided_slice %[[VTR0]], %{{.*}} offsets = [0, 0], strides = [1, 1] : vector<2x[2]xf32> into vector<4x[2]xf32>
//  ALL-NEXT:     %[[VTR1:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C2]]], %{{.*}} : memref<?x4xf32>, vector<2x[2]xf32>
//  ALL-NEXT:     %[[VEC1:.*]] = vector.insert_strided_slice %[[VTR1]], %[[VEC0]] offsets = [2, 0], strides = [1, 1] : vector<2x[2]xf32> into vector<4x[2]xf32>
//  ALL-NEXT:     return %[[VEC1]] : vector<4x[2]xf32>
#map0 = affine_map<(d0, d1) -> (d1, d0)>
func.func @transfer_read_unroll_permutation_scalable(%mem : memref<?x4xf32>) -> vector<4x[2]xf32> {
  %c0 = arith.constant 0 : index
  %cf0 = arith.constant 0.0 : f32
  %res = vector.transfer_read %mem[%c0, %c0], %cf0 {permutation_map = #map0} : memref<?x4xf32>, vector<4x[2]xf32>
  return %res : vector<4x[2]xf32>
}

// -----

// ALL-LABEL:   func @transfer_read_unroll_broadcast
// CHECK-DAG:     %[[C2:.*]] = arith.constant 2 : index
// CHECK-DAG:     %[[C0:.*]] = arith.constant 0 : index
// CHECK:         %[[VTR0:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C0]]], %{{.*}} : memref<6x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC0:.*]] = vector.insert_strided_slice %[[VTR0]], %{{.*}} offsets = [0, 0], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// CHECK-NEXT:    %[[VTR1:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C2]]], %{{.*}} : memref<6x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC1:.*]] = vector.insert_strided_slice %[[VTR1]], %[[VEC0]] offsets = [0, 2], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// CHECK-NEXT:    %[[VTR2:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C0]]], %{{.*}} : memref<6x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC2:.*]] = vector.insert_strided_slice %[[VTR2]], %[[VEC1]] offsets = [2, 0], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// CHECK-NEXT:    %[[VTR3:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C2]]], %{{.*}} : memref<6x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC3:.*]] = vector.insert_strided_slice %[[VTR3]], %[[VEC2]] offsets = [2, 2], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// CHECK-NEXT:    %[[VTR4:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C0]]], %{{.*}} : memref<6x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC4:.*]] = vector.insert_strided_slice %[[VTR4]], %[[VEC3]] offsets = [4, 0], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// CHECK-NEXT:    %[[VTR5:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C2]]], %{{.*}} : memref<6x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC5:.*]] = vector.insert_strided_slice %[[VTR5]], %[[VEC4]] offsets = [4, 2], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// CHECK-NEXT:    return %[[VEC5]] : vector<6x4xf32>
#map0 = affine_map<(d0, d1) -> (0, d1)>
func.func @transfer_read_unroll_broadcast(%mem : memref<6x4xf32>) -> vector<6x4xf32> {
  %c0 = arith.constant 0 : index
  %cf0 = arith.constant 0.0 : f32
  %res = vector.transfer_read %mem[%c0, %c0], %cf0 {permutation_map = #map0} : memref<6x4xf32>, vector<6x4xf32>
  return %res : vector<6x4xf32>
}

// -----

// TargetShape is [2x2]
// ALL-LABEL:   func @transfer_read_unroll_broadcast_scalable
//   ALL-DAG:     %[[C0:.*]] = arith.constant 0 : index
//       ALL:     %[[VTR0:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C0]]], %{{.*}} : memref<4x?xf32>, vector<2x[2]xf32>
//  ALL-NEXT:     %[[VEC0:.*]] = vector.insert_strided_slice %[[VTR0]], %{{.*}} offsets = [0, 0], strides = [1, 1] : vector<2x[2]xf32> into vector<4x[2]xf32>
//  ALL-NEXT:     %[[VTR1:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C0]]], %{{.*}} : memref<4x?xf32>, vector<2x[2]xf32>
//  ALL-NEXT:     %[[VEC1:.*]] = vector.insert_strided_slice %[[VTR1]], %[[VEC0]] offsets = [2, 0], strides = [1, 1] : vector<2x[2]xf32> into vector<4x[2]xf32>
//  ALL-NEXT:     return %[[VEC1]] : vector<4x[2]xf32>
#map0 = affine_map<(d0, d1) -> (0, d1)>
func.func @transfer_read_unroll_broadcast_scalable(%mem : memref<4x?xf32>) -> vector<4x[2]xf32> {
  %c0 = arith.constant 0 : index
  %cf0 = arith.constant 0.0 : f32
  %res = vector.transfer_read %mem[%c0, %c0], %cf0 {permutation_map = #map0} : memref<4x?xf32>, vector<4x[2]xf32>
  return %res : vector<4x[2]xf32>
}

// -----

// ALL-LABEL:   func @transfer_read_unroll_broadcast_permuation
// CHECK-DAG:     %[[C4:.*]] = arith.constant 4 : index
// CHECK-DAG:     %[[C2:.*]] = arith.constant 2 : index
// CHECK-DAG:     %[[C0:.*]] = arith.constant 0 : index
// CHECK:         %[[VTR0:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C0]]], %{{.*}} : memref<6x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC0:.*]] = vector.insert_strided_slice %[[VTR0]], %{{.*}} offsets = [0, 0], strides = [1, 1] : vector<2x2xf32> into vector<4x6xf32>
// CHECK-NEXT:    %[[VTR1:.*]] = vector.transfer_read {{.*}}[%[[C2]], %[[C0]]], %{{.*}} : memref<6x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC1:.*]] = vector.insert_strided_slice %[[VTR1]], %[[VEC0]] offsets = [0, 2], strides = [1, 1] : vector<2x2xf32> into vector<4x6xf32>
// CHECK-NEXT:    %[[VTR2:.*]] = vector.transfer_read {{.*}}[%[[C4]], %[[C0]]], %{{.*}} : memref<6x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC2:.*]] = vector.insert_strided_slice %[[VTR2]], %[[VEC1]] offsets = [0, 4], strides = [1, 1] : vector<2x2xf32> into vector<4x6xf32>
// CHECK-NEXT:    %[[VTR3:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C0]]], %{{.*}} : memref<6x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC3:.*]] = vector.insert_strided_slice %[[VTR3]], %[[VEC2]] offsets = [2, 0], strides = [1, 1] : vector<2x2xf32> into vector<4x6xf32>
// CHECK-NEXT:    %[[VTR4:.*]] = vector.transfer_read {{.*}}[%[[C2]], %[[C0]]], %{{.*}} : memref<6x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC4:.*]] = vector.insert_strided_slice %[[VTR4]], %[[VEC3]] offsets = [2, 2], strides = [1, 1] : vector<2x2xf32> into vector<4x6xf32>
// CHECK-NEXT:    %[[VTR5:.*]] = vector.transfer_read {{.*}}[%[[C4]], %[[C0]]], %{{.*}} : memref<6x4xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC5:.*]] = vector.insert_strided_slice %[[VTR5]], %[[VEC4]] offsets = [2, 4], strides = [1, 1] : vector<2x2xf32> into vector<4x6xf32>
// CHECK-NEXT:    return %[[VEC5]] : vector<4x6xf32>
#map0 = affine_map<(d0, d1) -> (0, d0)>
func.func @transfer_read_unroll_broadcast_permuation(%mem : memref<6x4xf32>) -> vector<4x6xf32> {
  %c0 = arith.constant 0 : index
  %cf0 = arith.constant 0.0 : f32
  %res = vector.transfer_read %mem[%c0, %c0], %cf0 {permutation_map = #map0} : memref<6x4xf32>, vector<4x6xf32>
  return %res : vector<4x6xf32>
}

// -----

// ALL-LABEL:   func @transfer_read_unroll_different_rank
// CHECK-DAG:     %[[C4:.*]] = arith.constant 4 : index
// CHECK-DAG:     %[[C2:.*]] = arith.constant 2 : index
// CHECK-DAG:     %[[C0:.*]] = arith.constant 0 : index
// CHECK:         %[[VTR0:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C0]], %[[C0]]], %{{.*}} : memref<?x?x?xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC0:.*]] = vector.insert_strided_slice %[[VTR0]], %{{.*}} offsets = [0, 0], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// CHECK-NEXT:    %[[VTR1:.*]] = vector.transfer_read {{.*}}[%[[C2]], %[[C0]], %[[C0]]], %{{.*}} : memref<?x?x?xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC1:.*]] = vector.insert_strided_slice %[[VTR1]], %[[VEC0]] offsets = [0, 2], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// CHECK-NEXT:    %[[VTR2:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C0]], %[[C2]]], %{{.*}} : memref<?x?x?xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC2:.*]] = vector.insert_strided_slice %[[VTR2]], %[[VEC1]] offsets = [2, 0], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// CHECK-NEXT:    %[[VTR3:.*]] = vector.transfer_read {{.*}}[%[[C2]], %[[C0]], %[[C2]]], %{{.*}} : memref<?x?x?xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC3:.*]] = vector.insert_strided_slice %[[VTR3]], %[[VEC2]] offsets = [2, 2], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// CHECK-NEXT:    %[[VTR4:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C0]], %[[C4]]], %{{.*}} : memref<?x?x?xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC4:.*]] = vector.insert_strided_slice %[[VTR4]], %[[VEC3]] offsets = [4, 0], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// CHECK-NEXT:    %[[VTR5:.*]] = vector.transfer_read {{.*}}[%[[C2]], %[[C0]], %[[C4]]], %{{.*}} : memref<?x?x?xf32>, vector<2x2xf32>
// CHECK-NEXT:    %[[VEC5:.*]] = vector.insert_strided_slice %[[VTR5]], %[[VEC4]] offsets = [4, 2], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// CHECK-NEXT:    return %[[VEC5]] : vector<6x4xf32>

// ORDER-DAG:     %[[C4:.*]] = arith.constant 4 : index
// ORDER-DAG:     %[[C2:.*]] = arith.constant 2 : index
// ORDER-DAG:     %[[C0:.*]] = arith.constant 0 : index
// ORDER:         %[[VTR0:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C0]], %[[C0]]], %{{.*}} : memref<?x?x?xf32>, vector<2x2xf32>
// ORDER-NEXT:    %[[VEC0:.*]] = vector.insert_strided_slice %[[VTR0]], %{{.*}} offsets = [0, 0], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// ORDER-NEXT:    %[[VTR1:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C0]], %[[C2]]], %{{.*}} : memref<?x?x?xf32>, vector<2x2xf32>
// ORDER-NEXT:    %[[VEC1:.*]] = vector.insert_strided_slice %[[VTR1]], %[[VEC0]] offsets = [2, 0], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// ORDER-NEXT:    %[[VTR2:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C0]], %[[C4]]], %{{.*}} : memref<?x?x?xf32>, vector<2x2xf32>
// ORDER-NEXT:    %[[VEC2:.*]] = vector.insert_strided_slice %[[VTR2]], %[[VEC1]] offsets = [4, 0], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// ORDER-NEXT:    %[[VTR3:.*]] = vector.transfer_read {{.*}}[%[[C2]], %[[C0]], %[[C0]]], %{{.*}} : memref<?x?x?xf32>, vector<2x2xf32>
// ORDER-NEXT:    %[[VEC3:.*]] = vector.insert_strided_slice %[[VTR3]], %[[VEC2]] offsets = [0, 2], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// ORDER-NEXT:    %[[VTR4:.*]] = vector.transfer_read {{.*}}[%[[C2]], %[[C0]], %[[C2]]], %{{.*}} : memref<?x?x?xf32>, vector<2x2xf32>
// ORDER-NEXT:    %[[VEC4:.*]] = vector.insert_strided_slice %[[VTR4]], %[[VEC3]] offsets = [2, 2], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// ORDER-NEXT:    %[[VTR5:.*]] = vector.transfer_read {{.*}}[%[[C2]], %[[C0]], %[[C4]]], %{{.*}} : memref<?x?x?xf32>, vector<2x2xf32>
// ORDER-NEXT:    %[[VEC5:.*]] = vector.insert_strided_slice %[[VTR5]], %[[VEC4]] offsets = [4, 2], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// ORDER-NEXT:    return %[[VEC5]] : vector<6x4xf32>

#map0 = affine_map<(d0, d1, d2) -> (d2, d0)>
func.func @transfer_read_unroll_different_rank(%mem : memref<?x?x?xf32>) -> vector<6x4xf32> {
  %c0 = arith.constant 0 : index
  %cf0 = arith.constant 0.0 : f32
  %res = vector.transfer_read %mem[%c0, %c0, %c0], %cf0 {permutation_map = #map0} : memref<?x?x?xf32>, vector<6x4xf32>
  return %res : vector<6x4xf32>
}

// -----

// TargetShape is [2x2]
// ALL-LABEL:   func @transfer_read_unroll_different_rank_scalable
//   ALL-DAG:     %[[C4:.*]] = arith.constant 4 : index
//   ALL-DAG:     %[[C2:.*]] = arith.constant 2 : index
//   ALL-DAG:     %[[C0:.*]] = arith.constant 0 : index
//       ALL:     %[[VTR0:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C0]], %[[C0]]], %{{.*}} : memref<?x?x?xf32>, vector<2x[2]xf32>
//  ALL-NEXT:     %[[VEC0:.*]] = vector.insert_strided_slice %[[VTR0]], %{{.*}} offsets = [0, 0], strides = [1, 1] : vector<2x[2]xf32> into vector<6x[2]xf32>
//  ALL-NEXT:     %[[VTR1:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C0]], %[[C2]]], %{{.*}} : memref<?x?x?xf32>, vector<2x[2]xf32>
//  ALL-NEXT:     %[[VEC1:.*]] = vector.insert_strided_slice %[[VTR1]], %[[VEC0]] offsets = [2, 0], strides = [1, 1] : vector<2x[2]xf32> into vector<6x[2]xf32>
//  ALL-NEXT:     %[[VTR2:.*]] = vector.transfer_read {{.*}}[%[[C0]], %[[C0]], %[[C4]]], %{{.*}} : memref<?x?x?xf32>, vector<2x[2]xf32>
//  ALL-NEXT:     %[[VEC2:.*]] = vector.insert_strided_slice %[[VTR2]], %[[VEC1]] offsets = [4, 0], strides = [1, 1] : vector<2x[2]xf32> into vector<6x[2]xf32>
//  ALL-NEXT:     return %[[VEC2]] : vector<6x[2]xf32>
#map0 = affine_map<(d0, d1, d2) -> (d2, d0)>
func.func @transfer_read_unroll_different_rank_scalable(%mem : memref<?x?x?xf32>) -> vector<6x[2]xf32> {
  %c0 = arith.constant 0 : index
  %cf0 = arith.constant 0.0 : f32
  %res = vector.transfer_read %mem[%c0, %c0, %c0], %cf0 {permutation_map = #map0} : memref<?x?x?xf32>, vector<6x[2]xf32>
  return %res : vector<6x[2]xf32>
}

// -----

// ALL-LABEL:   func @vector_gather_unroll
// ALL-SAME:      %[[MEM:.*]]: memref<?x?x?xf32>
// ALL-SAME:      %[[INDICES:.*]]: vector<6x4xindex>
// ALL-SAME:      %[[MASK:.*]]: vector<6x4xi1>
// ALL-SAME:      %[[PT:.*]]: vector<6x4xf32>

// CHECK-DAG:     %[[C0:.*]] = arith.constant 0 : index
// CHECK:         %[[IDX0:.*]] = vector.extract_strided_slice %[[INDICES]] offsets = [0, 0], sizes = [2, 2], strides = [1, 1] : vector<6x4xindex> to vector<2x2xindex>
// CHECK-NEXT:    %[[MASK0:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [0, 0], sizes = [2, 2], strides = [1, 1] : vector<6x4xi1> to vector<2x2xi1>
// CHECK-NEXT:    %[[PASS0:.*]] = vector.extract_strided_slice %[[PT]] offsets = [0, 0], sizes = [2, 2], strides = [1, 1] : vector<6x4xf32> to vector<2x2xf32>
// CHECK-NEXT:    %[[VGT0:.*]] = vector.gather {{.*}}[%[[C0]], %[[C0]], %[[C0]]] [%[[IDX0]]], %[[MASK0]], %[[PASS0]] : memref<?x?x?xf32>, vector<2x2xindex>, vector<2x2xi1>, vector<2x2xf32> into vector<2x2xf32>
// CHECK-NEXT:    %[[VEC0:.*]] = vector.insert_strided_slice %[[VGT0]], %{{.*}} offsets = [0, 0], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// CHECK-NEXT:    %[[IDX1:.*]] = vector.extract_strided_slice %[[INDICES]] offsets = [0, 2], sizes = [2, 2], strides = [1, 1] : vector<6x4xindex> to vector<2x2xindex>
// CHECK-NEXT:    %[[MASK1:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [0, 2], sizes = [2, 2], strides = [1, 1] : vector<6x4xi1> to vector<2x2xi1>
// CHECK-NEXT:    %[[PASS1:.*]] = vector.extract_strided_slice %[[PT]] offsets = [0, 2], sizes = [2, 2], strides = [1, 1] : vector<6x4xf32> to vector<2x2xf32>
// CHECK-NEXT:    %[[VGT1:.*]] = vector.gather {{.*}}[%[[C0]], %[[C0]], %[[C0]]] [%[[IDX1]]], %[[MASK1]], %[[PASS1]] : memref<?x?x?xf32>, vector<2x2xindex>, vector<2x2xi1>, vector<2x2xf32> into vector<2x2xf32>
// CHECK-NEXT:    %[[VEC1:.*]] = vector.insert_strided_slice %[[VGT1]], %[[VEC0]] offsets = [0, 2], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// CHECK-NEXT:    %[[IDX2:.*]] = vector.extract_strided_slice %[[INDICES]] offsets = [2, 0], sizes = [2, 2], strides = [1, 1] : vector<6x4xindex> to vector<2x2xindex>
// CHECK-NEXT:    %[[MASK2:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [2, 0], sizes = [2, 2], strides = [1, 1] : vector<6x4xi1> to vector<2x2xi1>
// CHECK-NEXT:    %[[PASS2:.*]] = vector.extract_strided_slice %[[PT]] offsets = [2, 0], sizes = [2, 2], strides = [1, 1] : vector<6x4xf32> to vector<2x2xf32>
// CHECK-NEXT:    %[[VGT2:.*]] = vector.gather {{.*}}[%[[C0]], %[[C0]], %[[C0]]] [%[[IDX2]]], %[[MASK2]], %[[PASS2]] : memref<?x?x?xf32>, vector<2x2xindex>, vector<2x2xi1>, vector<2x2xf32> into vector<2x2xf32>
// CHECK-NEXT:    %[[VEC2:.*]] = vector.insert_strided_slice %[[VGT2]], %[[VEC1]] offsets = [2, 0], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// CHECK-NEXT:    %[[IDX3:.*]] = vector.extract_strided_slice %[[INDICES]] offsets = [2, 2], sizes = [2, 2], strides = [1, 1] : vector<6x4xindex> to vector<2x2xindex>
// CHECK-NEXT:    %[[MASK3:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [2, 2], sizes = [2, 2], strides = [1, 1] : vector<6x4xi1> to vector<2x2xi1>
// CHECK-NEXT:    %[[PASS3:.*]] = vector.extract_strided_slice %[[PT]] offsets = [2, 2], sizes = [2, 2], strides = [1, 1] : vector<6x4xf32> to vector<2x2xf32>
// CHECK-NEXT:    %[[VGT3:.*]] = vector.gather {{.*}}[%[[C0]], %[[C0]], %[[C0]]] [%[[IDX3]]], %[[MASK3]], %[[PASS3]] : memref<?x?x?xf32>, vector<2x2xindex>, vector<2x2xi1>, vector<2x2xf32> into vector<2x2xf32>
// CHECK-NEXT:    %[[VEC3:.*]] = vector.insert_strided_slice %[[VGT3]], %[[VEC2]] offsets = [2, 2], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// CHECK-NEXT:    %[[IDX4:.*]] = vector.extract_strided_slice %[[INDICES]] offsets = [4, 0], sizes = [2, 2], strides = [1, 1] : vector<6x4xindex> to vector<2x2xindex>
// CHECK-NEXT:    %[[MASK4:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [4, 0], sizes = [2, 2], strides = [1, 1] : vector<6x4xi1> to vector<2x2xi1>
// CHECK-NEXT:    %[[PASS4:.*]] = vector.extract_strided_slice %[[PT]] offsets = [4, 0], sizes = [2, 2], strides = [1, 1] : vector<6x4xf32> to vector<2x2xf32>
// CHECK-NEXT:    %[[VGT4:.*]] = vector.gather {{.*}}[%[[C0]], %[[C0]], %[[C0]]] [%[[IDX4]]], %[[MASK4]], %[[PASS4]] : memref<?x?x?xf32>, vector<2x2xindex>, vector<2x2xi1>, vector<2x2xf32> into vector<2x2xf32>
// CHECK-NEXT:    %[[VEC4:.*]] = vector.insert_strided_slice %[[VGT4]], %[[VEC3]] offsets = [4, 0], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// CHECK-NEXT:    %[[IDX5:.*]] = vector.extract_strided_slice %[[INDICES]] offsets = [4, 2], sizes = [2, 2], strides = [1, 1] : vector<6x4xindex> to vector<2x2xindex>
// CHECK-NEXT:    %[[MASK5:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [4, 2], sizes = [2, 2], strides = [1, 1] : vector<6x4xi1> to vector<2x2xi1>
// CHECK-NEXT:    %[[PASS5:.*]] = vector.extract_strided_slice %[[PT]] offsets = [4, 2], sizes = [2, 2], strides = [1, 1] : vector<6x4xf32> to vector<2x2xf32>
// CHECK-NEXT:    %[[VGT5:.*]] = vector.gather {{.*}}[%[[C0]], %[[C0]], %[[C0]]] [%[[IDX5]]], %[[MASK5]], %[[PASS5]] : memref<?x?x?xf32>, vector<2x2xindex>, vector<2x2xi1>, vector<2x2xf32> into vector<2x2xf32>
// CHECK-NEXT:    %[[VEC5:.*]] = vector.insert_strided_slice %[[VGT5]], %[[VEC4]] offsets = [4, 2], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// CHECK-NEXT:    return %[[VEC5]] : vector<6x4xf32>

// ORDER-DAG:     %[[C0:.*]] = arith.constant 0 : index
// ORDER:         %[[IDX0:.*]] = vector.extract_strided_slice %[[INDICES]] offsets = [0, 0], sizes = [2, 2], strides = [1, 1] : vector<6x4xindex> to vector<2x2xindex>
// ORDER-NEXT:    %[[MASK0:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [0, 0], sizes = [2, 2], strides = [1, 1] : vector<6x4xi1> to vector<2x2xi1>
// ORDER-NEXT:    %[[PASS0:.*]] = vector.extract_strided_slice %[[PT]] offsets = [0, 0], sizes = [2, 2], strides = [1, 1] : vector<6x4xf32> to vector<2x2xf32>
// ORDER-NEXT:    %[[VGT0:.*]] = vector.gather {{.*}}[%[[C0]], %[[C0]], %[[C0]]] [%[[IDX0]]], %[[MASK0]], %[[PASS0]] : memref<?x?x?xf32>, vector<2x2xindex>, vector<2x2xi1>, vector<2x2xf32> into vector<2x2xf32>
// ORDER-NEXT:    %[[VEC0:.*]] = vector.insert_strided_slice %[[VGT0]], %{{.*}} offsets = [0, 0], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// ORDER-NEXT:    %[[IDX1:.*]] = vector.extract_strided_slice %[[INDICES]] offsets = [2, 0], sizes = [2, 2], strides = [1, 1] : vector<6x4xindex> to vector<2x2xindex>
// ORDER-NEXT:    %[[MASK1:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [2, 0], sizes = [2, 2], strides = [1, 1] : vector<6x4xi1> to vector<2x2xi1>
// ORDER-NEXT:    %[[PASS1:.*]] = vector.extract_strided_slice %[[PT]] offsets = [2, 0], sizes = [2, 2], strides = [1, 1] : vector<6x4xf32> to vector<2x2xf32>
// ORDER-NEXT:    %[[VGT1:.*]] = vector.gather {{.*}}[%[[C0]], %[[C0]], %[[C0]]] [%[[IDX1]]], %[[MASK1]], %[[PASS1]] : memref<?x?x?xf32>, vector<2x2xindex>, vector<2x2xi1>, vector<2x2xf32> into vector<2x2xf32>
// ORDER-NEXT:    %[[VEC1:.*]] = vector.insert_strided_slice %[[VGT1]], %[[VEC0]] offsets = [2, 0], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// ORDER-NEXT:    %[[IDX2:.*]] = vector.extract_strided_slice %[[INDICES]] offsets = [4, 0], sizes = [2, 2], strides = [1, 1] : vector<6x4xindex> to vector<2x2xindex>
// ORDER-NEXT:    %[[MASK2:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [4, 0], sizes = [2, 2], strides = [1, 1] : vector<6x4xi1> to vector<2x2xi1>
// ORDER-NEXT:    %[[PASS2:.*]] = vector.extract_strided_slice %[[PT]] offsets = [4, 0], sizes = [2, 2], strides = [1, 1] : vector<6x4xf32> to vector<2x2xf32>
// ORDER-NEXT:    %[[VGT2:.*]] = vector.gather {{.*}}[%[[C0]], %[[C0]], %[[C0]]] [%[[IDX2]]], %[[MASK2]], %[[PASS2]] : memref<?x?x?xf32>, vector<2x2xindex>, vector<2x2xi1>, vector<2x2xf32> into vector<2x2xf32>
// ORDER-NEXT:    %[[VEC2:.*]] = vector.insert_strided_slice %[[VGT2]], %[[VEC1]] offsets = [4, 0], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// ORDER-NEXT:    %[[IDX3:.*]] = vector.extract_strided_slice %[[INDICES]] offsets = [0, 2], sizes = [2, 2], strides = [1, 1] : vector<6x4xindex> to vector<2x2xindex>
// ORDER-NEXT:    %[[MASK3:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [0, 2], sizes = [2, 2], strides = [1, 1] : vector<6x4xi1> to vector<2x2xi1>
// ORDER-NEXT:    %[[PASS3:.*]] = vector.extract_strided_slice %[[PT]] offsets = [0, 2], sizes = [2, 2], strides = [1, 1] : vector<6x4xf32> to vector<2x2xf32>
// ORDER-NEXT:    %[[VGT3:.*]] = vector.gather {{.*}}[%[[C0]], %[[C0]], %[[C0]]] [%[[IDX3]]], %[[MASK3]], %[[PASS3]] : memref<?x?x?xf32>, vector<2x2xindex>, vector<2x2xi1>, vector<2x2xf32> into vector<2x2xf32>
// ORDER-NEXT:    %[[VEC3:.*]] = vector.insert_strided_slice %[[VGT3]], %[[VEC2]] offsets = [0, 2], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// ORDER-NEXT:    %[[IDX4:.*]] = vector.extract_strided_slice %[[INDICES]] offsets = [2, 2], sizes = [2, 2], strides = [1, 1] : vector<6x4xindex> to vector<2x2xindex>
// ORDER-NEXT:    %[[MASK4:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [2, 2], sizes = [2, 2], strides = [1, 1] : vector<6x4xi1> to vector<2x2xi1>
// ORDER-NEXT:    %[[PASS4:.*]] = vector.extract_strided_slice %[[PT]] offsets = [2, 2], sizes = [2, 2], strides = [1, 1] : vector<6x4xf32> to vector<2x2xf32>
// ORDER-NEXT:    %[[VGT4:.*]] = vector.gather {{.*}}[%[[C0]], %[[C0]], %[[C0]]] [%[[IDX4]]], %[[MASK4]], %[[PASS4]] : memref<?x?x?xf32>, vector<2x2xindex>, vector<2x2xi1>, vector<2x2xf32> into vector<2x2xf32>
// ORDER-NEXT:    %[[VEC4:.*]] = vector.insert_strided_slice %[[VGT4]], %[[VEC3]] offsets = [2, 2], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// ORDER-NEXT:    %[[IDX5:.*]] = vector.extract_strided_slice %[[INDICES]] offsets = [4, 2], sizes = [2, 2], strides = [1, 1] : vector<6x4xindex> to vector<2x2xindex>
// ORDER-NEXT:    %[[MASK5:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [4, 2], sizes = [2, 2], strides = [1, 1] : vector<6x4xi1> to vector<2x2xi1>
// ORDER-NEXT:    %[[PASS5:.*]] = vector.extract_strided_slice %[[PT]] offsets = [4, 2], sizes = [2, 2], strides = [1, 1] : vector<6x4xf32> to vector<2x2xf32>
// ORDER-NEXT:    %[[VGT5:.*]] = vector.gather {{.*}}[%[[C0]], %[[C0]], %[[C0]]] [%[[IDX5]]], %[[MASK5]], %[[PASS5]] : memref<?x?x?xf32>, vector<2x2xindex>, vector<2x2xi1>, vector<2x2xf32> into vector<2x2xf32>
// ORDER-NEXT:    %[[VEC5:.*]] = vector.insert_strided_slice %[[VGT5]], %[[VEC4]] offsets = [4, 2], strides = [1, 1] : vector<2x2xf32> into vector<6x4xf32>
// ORDER-NEXT:    return %[[VEC5]] : vector<6x4xf32>

func.func @vector_gather_unroll(%mem : memref<?x?x?xf32>,
                                %indices : vector<6x4xindex>,
                                %mask : vector<6x4xi1>,
                                %pass_thru : vector<6x4xf32>) -> vector<6x4xf32> {
  %c0 = arith.constant 0 : index
  %res = vector.gather %mem[%c0, %c0, %c0] [%indices], %mask, %pass_thru : memref<?x?x?xf32>, vector<6x4xindex>, vector<6x4xi1>, vector<6x4xf32> into vector<6x4xf32>
  return %res : vector<6x4xf32>
}

// -----

// Only a scalable trailing dim is supported. The target shape keeps it whole,
// so only the leading dim is unrolled and the tiles stay scalable.

// TargetShape is [2x2]
// ALL-LABEL:   func @vector_gather_unroll_scalable
// ALL-SAME:      %[[MEM:.*]]: memref<?x?x?xf32>
// ALL-SAME:      %[[INDICES:.*]]: vector<6x[2]xindex>
// ALL-SAME:      %[[MASK:.*]]: vector<6x[2]xi1>
// ALL-SAME:      %[[PT:.*]]: vector<6x[2]xf32>
//       ALL:     %[[C0:.*]] = arith.constant 0 : index
//       ALL:     %[[IDX0:.*]] = vector.extract_strided_slice %[[INDICES]] offsets = [0, 0], sizes = [2, 2], strides = [1, 1] : vector<6x[2]xindex> to vector<2x[2]xindex>
//  ALL-NEXT:     %[[MASK0:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [0, 0], sizes = [2, 2], strides = [1, 1] : vector<6x[2]xi1> to vector<2x[2]xi1>
//  ALL-NEXT:     %[[PASS0:.*]] = vector.extract_strided_slice %[[PT]] offsets = [0, 0], sizes = [2, 2], strides = [1, 1] : vector<6x[2]xf32> to vector<2x[2]xf32>
//  ALL-NEXT:     %[[VGT0:.*]] = vector.gather %[[MEM]][%[[C0]], %[[C0]], %[[C0]]] [%[[IDX0]]], %[[MASK0]], %[[PASS0]] : memref<?x?x?xf32>, vector<2x[2]xindex>, vector<2x[2]xi1>, vector<2x[2]xf32> into vector<2x[2]xf32>
//  ALL-NEXT:     %[[VEC0:.*]] = vector.insert_strided_slice %[[VGT0]], %{{.*}} offsets = [0, 0], strides = [1, 1] : vector<2x[2]xf32> into vector<6x[2]xf32>
//  ALL-NEXT:     %[[IDX1:.*]] = vector.extract_strided_slice %[[INDICES]] offsets = [2, 0], sizes = [2, 2], strides = [1, 1] : vector<6x[2]xindex> to vector<2x[2]xindex>
//  ALL-NEXT:     %[[MASK1:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [2, 0], sizes = [2, 2], strides = [1, 1] : vector<6x[2]xi1> to vector<2x[2]xi1>
//  ALL-NEXT:     %[[PASS1:.*]] = vector.extract_strided_slice %[[PT]] offsets = [2, 0], sizes = [2, 2], strides = [1, 1] : vector<6x[2]xf32> to vector<2x[2]xf32>
//  ALL-NEXT:     %[[VGT1:.*]] = vector.gather %[[MEM]][%[[C0]], %[[C0]], %[[C0]]] [%[[IDX1]]], %[[MASK1]], %[[PASS1]] : memref<?x?x?xf32>, vector<2x[2]xindex>, vector<2x[2]xi1>, vector<2x[2]xf32> into vector<2x[2]xf32>
//  ALL-NEXT:     %[[VEC1:.*]] = vector.insert_strided_slice %[[VGT1]], %[[VEC0]] offsets = [2, 0], strides = [1, 1] : vector<2x[2]xf32> into vector<6x[2]xf32>
//  ALL-NEXT:     %[[IDX2:.*]] = vector.extract_strided_slice %[[INDICES]] offsets = [4, 0], sizes = [2, 2], strides = [1, 1] : vector<6x[2]xindex> to vector<2x[2]xindex>
//  ALL-NEXT:     %[[MASK2:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [4, 0], sizes = [2, 2], strides = [1, 1] : vector<6x[2]xi1> to vector<2x[2]xi1>
//  ALL-NEXT:     %[[PASS2:.*]] = vector.extract_strided_slice %[[PT]] offsets = [4, 0], sizes = [2, 2], strides = [1, 1] : vector<6x[2]xf32> to vector<2x[2]xf32>
//  ALL-NEXT:     %[[VGT2:.*]] = vector.gather %[[MEM]][%[[C0]], %[[C0]], %[[C0]]] [%[[IDX2]]], %[[MASK2]], %[[PASS2]] : memref<?x?x?xf32>, vector<2x[2]xindex>, vector<2x[2]xi1>, vector<2x[2]xf32> into vector<2x[2]xf32>
//  ALL-NEXT:     %[[VEC2:.*]] = vector.insert_strided_slice %[[VGT2]], %[[VEC1]] offsets = [4, 0], strides = [1, 1] : vector<2x[2]xf32> into vector<6x[2]xf32>
//  ALL-NEXT:     return %[[VEC2]] : vector<6x[2]xf32>
func.func @vector_gather_unroll_scalable(%mem : memref<?x?x?xf32>,
                                         %indices : vector<6x[2]xindex>,
                                         %mask : vector<6x[2]xi1>,
                                         %pass_thru : vector<6x[2]xf32>) -> vector<6x[2]xf32> {
  %c0 = arith.constant 0 : index
  %res = vector.gather %mem[%c0, %c0, %c0] [%indices], %mask, %pass_thru : memref<?x?x?xf32>, vector<6x[2]xindex>, vector<6x[2]xi1>, vector<6x[2]xf32> into vector<6x[2]xf32>
  return %res : vector<6x[2]xf32>
}

// -----

// Not supported: the target shape would split the scalable dim.

// TargetShape is [2x2]
// ALL-LABEL:   func @negative_vector_gather_unroll_scalable_split
//       ALL:     %[[RES:.*]] = vector.gather {{.*}} : memref<?x?x?xf32>, vector<6x[4]xindex>, vector<6x[4]xi1>, vector<6x[4]xf32> into vector<6x[4]xf32>
//  ALL-NEXT:     return %[[RES]]
func.func @negative_vector_gather_unroll_scalable_split(%mem : memref<?x?x?xf32>,
                                                        %indices : vector<6x[4]xindex>,
                                                        %mask : vector<6x[4]xi1>,
                                                        %pass_thru : vector<6x[4]xf32>) -> vector<6x[4]xf32> {
  %c0 = arith.constant 0 : index
  %res = vector.gather %mem[%c0, %c0, %c0] [%indices], %mask, %pass_thru : memref<?x?x?xf32>, vector<6x[4]xindex>, vector<6x[4]xi1>, vector<6x[4]xf32> into vector<6x[4]xf32>
  return %res : vector<6x[4]xf32>
}

// -----

// Not supported: only a scalable trailing dim is.

// TargetShape is [2x2]
// ALL-LABEL:   func @negative_vector_gather_unroll_scalable_leading
//       ALL:     %[[RES:.*]] = vector.gather {{.*}} : memref<?x?x?xf32>, vector<[2]x4xindex>, vector<[2]x4xi1>, vector<[2]x4xf32> into vector<[2]x4xf32>
//  ALL-NEXT:     return %[[RES]]
func.func @negative_vector_gather_unroll_scalable_leading(%mem : memref<?x?x?xf32>,
                                                          %indices : vector<[2]x4xindex>,
                                                          %mask : vector<[2]x4xi1>,
                                                          %pass_thru : vector<[2]x4xf32>) -> vector<[2]x4xf32> {
  %c0 = arith.constant 0 : index
  %res = vector.gather %mem[%c0, %c0, %c0] [%indices], %mask, %pass_thru : memref<?x?x?xf32>, vector<[2]x4xindex>, vector<[2]x4xi1>, vector<[2]x4xf32> into vector<[2]x4xf32>
  return %res : vector<[2]x4xf32>
}

// -----

// Not supported: the target shape has a lower rank than the vector.

// TargetShape is [2x2]
// ALL-LABEL:   func @negative_vector_gather_unroll_rank_mismatch
//       ALL:     %[[RES:.*]] = vector.gather {{.*}} : memref<?x?x?xf32>, vector<4x4x4xindex>, vector<4x4x4xi1>, vector<4x4x4xf32> into vector<4x4x4xf32>
//  ALL-NEXT:     return %[[RES]]
func.func @negative_vector_gather_unroll_rank_mismatch(%mem : memref<?x?x?xf32>,
                                                       %indices : vector<4x4x4xindex>,
                                                       %mask : vector<4x4x4xi1>,
                                                       %pass_thru : vector<4x4x4xf32>) -> vector<4x4x4xf32> {
  %c0 = arith.constant 0 : index
  %res = vector.gather %mem[%c0, %c0, %c0] [%indices], %mask, %pass_thru : memref<?x?x?xf32>, vector<4x4x4xindex>, vector<4x4x4xi1>, vector<4x4x4xf32> into vector<4x4x4xf32>
  return %res : vector<4x4x4xf32>
}

// -----

// Verify that no redundant affine.apply ops are generated for zero offsets
// when the base indices are dynamic.

// ALL-LABEL: func @transfer_read_unroll_dynamic_index(
//  ALL-SAME:   %[[MEM:.*]]: memref<4x4xf32>,
//  ALL-SAME:   %[[IDX:.*]]: index
//       ALL:   vector.transfer_read %[[MEM]][%[[IDX]], %[[IDX]]], %{{.*}} : memref<4x4xf32>, vector<2x2xf32>
//   ALL-NOT:   affine.apply
//       ALL:   %[[MAP:.*]] = affine.apply {{.*}}(%[[IDX]])
//       ALL:   vector.transfer_read %[[MEM]][%[[MAP]], %[[IDX]]], %{{.*}} : memref<4x4xf32>, vector<2x2xf32>
func.func @transfer_read_unroll_dynamic_index(%mem : memref<4x4xf32>, %idx : index) -> vector<4x2xf32> {
  %cf0 = arith.constant 0.0 : f32
  %res = vector.transfer_read %mem[%idx, %idx], %cf0 : memref<4x4xf32>, vector<4x2xf32>
  return %res : vector<4x2xf32>
}

// -----

// TargetShape is [2x2]
// ALL-LABEL: func @transfer_read_unroll_dynamic_index_scalable(
//  ALL-SAME:   %[[MEM:.*]]: memref<4x?xf32>,
//  ALL-SAME:   %[[IDX:.*]]: index
//       ALL:   %[[VTR0:.*]] = vector.transfer_read %[[MEM]][%[[IDX]], %[[IDX]]], %{{.*}} : memref<4x?xf32>, vector<2x[2]xf32>
//  ALL-NEXT:   %[[VEC0:.*]] = vector.insert_strided_slice %[[VTR0]], %{{.*}} offsets = [0, 0], strides = [1, 1] : vector<2x[2]xf32> into vector<4x[2]xf32>
//  ALL-NEXT:   %[[MAP:.*]] = affine.apply {{.*}}(%[[IDX]])
//  ALL-NEXT:   %[[VTR1:.*]] = vector.transfer_read %[[MEM]][%[[MAP]], %[[IDX]]], %{{.*}} : memref<4x?xf32>, vector<2x[2]xf32>
//  ALL-NEXT:   %[[VEC1:.*]] = vector.insert_strided_slice %[[VTR1]], %[[VEC0]] offsets = [2, 0], strides = [1, 1] : vector<2x[2]xf32> into vector<4x[2]xf32>
//  ALL-NEXT:   return %[[VEC1]] : vector<4x[2]xf32>
func.func @transfer_read_unroll_dynamic_index_scalable(%mem : memref<4x?xf32>, %idx : index) -> vector<4x[2]xf32> {
  %cf0 = arith.constant 0.0 : f32
  %res = vector.transfer_read %mem[%idx, %idx], %cf0 : memref<4x?xf32>, vector<4x[2]xf32>
  return %res : vector<4x[2]xf32>
}

// -----

// ALL-LABEL: func @transfer_write_unroll_dynamic_index(
//  ALL-SAME:   %[[MEM:.*]]: memref<4x4xf32>,
//  ALL-SAME:   %[[VEC:.*]]: vector<4x2xf32>,
//  ALL-SAME:   %[[IDX:.*]]: index
//   ALL-NOT:   affine.apply
//       ALL:   vector.transfer_write %{{.*}}, %[[MEM]][%[[IDX]], %[[IDX]]] : vector<2x2xf32>, memref<4x4xf32>
//       ALL:   %[[MAP:.*]] = affine.apply {{.*}}(%[[IDX]])
//       ALL:   vector.transfer_write %{{.*}}, %[[MEM]][%[[MAP]], %[[IDX]]] : vector<2x2xf32>, memref<4x4xf32>
func.func @transfer_write_unroll_dynamic_index(%mem : memref<4x4xf32>, %vec : vector<4x2xf32>, %idx : index) {
  vector.transfer_write %vec, %mem[%idx, %idx] : vector<4x2xf32>, memref<4x4xf32>
  return
}

// -----

// TargetShape is [2x2]
// ALL-LABEL: func @transfer_write_unroll_dynamic_index_scalable(
//  ALL-SAME:   %[[MEM:.*]]: memref<4x?xf32>,
//  ALL-SAME:   %[[VEC:.*]]: vector<4x[2]xf32>,
//  ALL-SAME:   %[[IDX:.*]]: index
//       ALL:   %[[S0:.*]] = vector.extract_strided_slice %[[VEC]] offsets = [0, 0], sizes = [2, 2], strides = [1, 1] : vector<4x[2]xf32> to vector<2x[2]xf32>
//  ALL-NEXT:   vector.transfer_write %[[S0]], %[[MEM]][%[[IDX]], %[[IDX]]] : vector<2x[2]xf32>, memref<4x?xf32>
//  ALL-NEXT:   %[[S1:.*]] = vector.extract_strided_slice %[[VEC]] offsets = [2, 0], sizes = [2, 2], strides = [1, 1] : vector<4x[2]xf32> to vector<2x[2]xf32>
//  ALL-NEXT:   %[[MAP:.*]] = affine.apply {{.*}}(%[[IDX]])
//  ALL-NEXT:   vector.transfer_write %[[S1]], %[[MEM]][%[[MAP]], %[[IDX]]] : vector<2x[2]xf32>, memref<4x?xf32>
//  ALL-NEXT:   return
func.func @transfer_write_unroll_dynamic_index_scalable(%mem : memref<4x?xf32>, %vec : vector<4x[2]xf32>, %idx : index) {
  vector.transfer_write %vec, %mem[%idx, %idx] : vector<4x[2]xf32>, memref<4x?xf32>
  return
}

// -----

// Transfers masked by vector.mask are unrolled into one vector.mask per tile,
// each with its tile of the mask (and of the passthru, if any). The first three
// tests check tile [0, 2], which would not match if the mask dims were swapped,
// and that the last tile, [2, 2] in both unroll orders, provides the result
// (or, for the memref write, is the last op).

// TargetShape is [2x2]
// ALL-LABEL: func @masked_transfer_read_unroll(
//  ALL-SAME:     %[[MEM:.*]]: memref<4x4xf32>, %[[IDX:.*]]: index, %[[MASK:.*]]: vector<4x4xi1>
//   ALL-DAG:   %[[M:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [0, 2], sizes = [2, 2]
//   ALL-DAG:   %[[R:.*]] = vector.mask %[[M]] { vector.transfer_read %[[MEM]]{{.*}} : memref<4x4xf32>, vector<2x2xf32> } : vector<2x2xi1> -> vector<2x2xf32>
// (...) Tile [0, 0]
//
//   ALL-DAG:   vector.insert_strided_slice %[[R]], %{{.*}} offsets = [0, 2]
//
// (...) Tile [2, 0]
//
//       ALL:   %[[RES:.*]] = vector.insert_strided_slice %{{.*}}, %{{.*}} offsets = [2, 2]
//  ALL-NEXT:   return %[[RES]]
func.func @masked_transfer_read_unroll(%mem : memref<4x4xf32>, %idx : index, %mask : vector<4x4xi1>) -> vector<4x4xf32> {
  %cf0 = arith.constant 0.0 : f32
  %res = vector.mask %mask { vector.transfer_read %mem[%idx, %idx], %cf0 : memref<4x4xf32>, vector<4x4xf32> } : vector<4x4xi1> -> vector<4x4xf32>
  return %res : vector<4x4xf32>
}

// -----

// TargetShape is [2x2]
// ALL-LABEL: func @masked_transfer_read_passthru_unroll(
//  ALL-SAME:     %[[MASK:[a-z0-9]+]]: vector<4x4xi1>, %[[PASS:[a-z0-9]+]]: vector<4x4xf32>
//   ALL-DAG:   %[[M:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [0, 2], sizes = [2, 2]
//   ALL-DAG:   %[[P:.*]] = vector.extract_strided_slice %[[PASS]] offsets = [0, 2], sizes = [2, 2]
//   ALL-DAG:   vector.mask %[[M]], %[[P]] { vector.transfer_read {{.*}} : memref<4x4xf32>, vector<2x2xf32> } : vector<2x2xi1> -> vector<2x2xf32>
//       ALL:   %[[RES:.*]] = vector.insert_strided_slice %{{.*}}, %{{.*}} offsets = [2, 2]
//  ALL-NEXT:   return %[[RES]]
func.func @masked_transfer_read_passthru_unroll(%mem : memref<4x4xf32>, %idx : index, %mask : vector<4x4xi1>, %pass : vector<4x4xf32>) -> vector<4x4xf32> {
  %cf0 = arith.constant 0.0 : f32
  %res = vector.mask %mask, %pass { vector.transfer_read %mem[%idx, %idx], %cf0 : memref<4x4xf32>, vector<4x4xf32> } : vector<4x4xi1> -> vector<4x4xf32>
  return %res : vector<4x4xf32>
}

// -----

// TargetShape is [2x2]
// ALL-LABEL: func @masked_transfer_write_unroll(
//  ALL-SAME:     %[[MEM:.*]]: memref<4x4xf32>, %[[VEC:.*]]: vector<4x4xf32>, %[[IDX:.*]]: index, %[[MASK:.*]]: vector<4x4xi1>
//   ALL-DAG:   %[[V:.*]] = vector.extract_strided_slice %[[VEC]] offsets = [0, 2], sizes = [2, 2]
//   ALL-DAG:   %[[M:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [0, 2], sizes = [2, 2]
//   ALL-DAG:   vector.mask %[[M]] { vector.transfer_write %[[V]], %[[MEM]]{{.*}} : vector<2x2xf32>, memref<4x4xf32> } : vector<2x2xi1>
//       ALL:   %[[M3:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [2, 2], sizes = [2, 2]
//       ALL:   vector.mask %[[M3]] { vector.transfer_write {{.*}} : vector<2x2xf32>, memref<4x4xf32> } : vector<2x2xi1>
//  ALL-NEXT:   return
func.func @masked_transfer_write_unroll(%mem : memref<4x4xf32>, %vec : vector<4x4xf32>, %idx : index, %mask : vector<4x4xi1>) {
  vector.mask %mask { vector.transfer_write %vec, %mem[%idx, %idx] : vector<4x4xf32>, memref<4x4xf32> } : vector<4x4xi1>
  return
}

// -----

// With a tensor, each tile's vector.mask returns the updated tensor, which
// becomes the destination of the next tile.

// TargetShape is [2x2]
// ALL-LABEL: func @masked_transfer_write_tensor_unroll(
//  ALL-SAME:     %[[T:.*]]: tensor<4x4xf32>
//       ALL:   %[[T0:.*]] = vector.mask %{{.*}} { vector.transfer_write %{{.*}}, %[[T]][{{.*}}] : vector<2x2xf32>, tensor<4x4xf32> } : vector<2x2xi1> -> tensor<4x4xf32>
//       ALL:   %[[T1:.*]] = vector.mask %{{.*}} { vector.transfer_write %{{.*}}, %[[T0]][{{.*}}] : vector<2x2xf32>, tensor<4x4xf32> } : vector<2x2xi1> -> tensor<4x4xf32>
//       ALL:   %[[T2:.*]] = vector.mask %{{.*}} { vector.transfer_write %{{.*}}, %[[T1]][{{.*}}] : vector<2x2xf32>, tensor<4x4xf32> } : vector<2x2xi1> -> tensor<4x4xf32>
//       ALL:   %[[T3:.*]] = vector.mask %{{.*}} { vector.transfer_write %{{.*}}, %[[T2]][{{.*}}] : vector<2x2xf32>, tensor<4x4xf32> } : vector<2x2xi1> -> tensor<4x4xf32>
//       ALL:   return %[[T3]]
func.func @masked_transfer_write_tensor_unroll(%t : tensor<4x4xf32>, %vec : vector<4x4xf32>, %idx : index, %mask : vector<4x4xi1>) -> tensor<4x4xf32> {
  %res = vector.mask %mask { vector.transfer_write %vec, %t[%idx, %idx] : vector<4x4xf32>, tensor<4x4xf32> } : vector<4x4xi1> -> tensor<4x4xf32>
  return %res : tensor<4x4xf32>
}

// -----

// A minor identity map that drops the leading memref dim: the index of that dim
// is kept, and in_bounds is copied to each tile.

// TargetShape is [2x2]
// ALL-LABEL: func @masked_transfer_read_rank_reducing_unroll(
//  ALL-SAME:     %[[MEM:.*]]: memref<?x4x4xf32>, %[[K:.*]]: index, %[[IDX:.*]]: index, %[[MASK:.*]]: vector<4x4xi1>
//       ALL:   %[[M0:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [0, 0], sizes = [2, 2]
//       ALL:   vector.mask %[[M0]] { vector.transfer_read %[[MEM]][%[[K]], %[[IDX]], %[[IDX]]], %{{.*}} {in_bounds = [false, true]} : memref<?x4x4xf32>, vector<2x2xf32> }
// ALL-COUNT-3:   vector.mask %{{.*}} { vector.transfer_read %[[MEM]][%[[K]], {{.*}} {in_bounds = [false, true]}
//       ALL:   %[[RES:.*]] = vector.insert_strided_slice %{{.*}}, %{{.*}} offsets = [2, 2]
//  ALL-NEXT:   return %[[RES]]
func.func @masked_transfer_read_rank_reducing_unroll(%mem : memref<?x4x4xf32>, %k : index, %idx : index, %mask : vector<4x4xi1>) -> vector<4x4xf32> {
  %cf0 = arith.constant 0.0 : f32
  %res = vector.mask %mask { vector.transfer_read %mem[%k, %idx, %idx], %cf0 {in_bounds = [false, true]} : memref<?x4x4xf32>, vector<4x4xf32> } : vector<4x4xi1> -> vector<4x4xf32>
  return %res : vector<4x4xf32>
}

// -----

// With a permutation map, the mask is indexed in the order of the source dims,
// so the mask tile of the vector tile at [i, j] is at [j, i].

// TargetShape is [2x2]
// ALL-LABEL: func @masked_transfer_read_permutation_unroll(
//  ALL-SAME:     %[[MEM:.*]]: memref<6x4xf32>, %[[IDX:.*]]: index, %[[MASK:.*]]: vector<6x4xi1>
// Tile [0, 2]
//   ALL-DAG:   %[[M1:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [2, 0], sizes = [2, 2]
//   ALL-DAG:   %[[R1:.*]] = vector.mask %[[M1]] { vector.transfer_read %[[MEM]]
//   ALL-DAG:   vector.insert_strided_slice %[[R1]], %{{.*}} offsets = [0, 2]
//
// Tile [2, 4]
//   ALL-DAG:   %[[M2:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [4, 2], sizes = [2, 2]
//   ALL-DAG:   %[[R2:.*]] = vector.mask %[[M2]] { vector.transfer_read %[[MEM]]
//       ALL:   %[[RES:.*]] = vector.insert_strided_slice %[[R2]], %{{.*}} offsets = [2, 4]
//  ALL-NEXT:   return %[[RES]]
func.func @masked_transfer_read_permutation_unroll(%mem : memref<6x4xf32>, %idx : index, %mask : vector<6x4xi1>) -> vector<4x6xf32> {
  %cf0 = arith.constant 0.0 : f32
  %res = vector.mask %mask { vector.transfer_read %mem[%idx, %idx], %cf0 {permutation_map = affine_map<(d0, d1) -> (d1, d0)>} : memref<6x4xf32>, vector<4x6xf32> } : vector<6x4xi1> -> vector<4x6xf32>
  return %res : vector<4x6xf32>
}

// -----

// The passthru has the mask's shape, so both are sliced at the permuted offsets.
// The shape is not square, so a passthru with the vector's shape is invalid.

// TargetShape is [2x2]
// ALL-LABEL: func @masked_transfer_read_permutation_passthru_unroll(
//  ALL-SAME:     %[[MEM:.*]]: memref<6x4xf32>, %[[IDX:.*]]: index, %[[MASK:.*]]: vector<6x4xi1>, %[[PASS:.*]]: vector<6x4xf32>
// Tile [0, 4]
//   ALL-DAG:   %[[M40:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [4, 0], sizes = [2, 2]
//   ALL-DAG:   %[[P40:.*]] = vector.extract_strided_slice %[[PASS]] offsets = [4, 0], sizes = [2, 2]
//   ALL-DAG:   %[[R04:.*]] = vector.mask %[[M40]], %[[P40]] { vector.transfer_read %[[MEM]]
//   ALL-DAG:   vector.insert_strided_slice %[[R04]], %{{.*}} offsets = [0, 4]
//
// Tile [2, 4]
//
//       ALL:   %[[RES:.*]] = vector.insert_strided_slice %{{.*}}, %{{.*}} offsets = [2, 4]
//  ALL-NEXT:   return %[[RES]]
func.func @masked_transfer_read_permutation_passthru_unroll(%mem : memref<6x4xf32>, %idx : index, %mask : vector<6x4xi1>, %pass : vector<6x4xf32>) -> vector<4x6xf32> {
  %cf0 = arith.constant 0.0 : f32
  %res = vector.mask %mask, %pass { vector.transfer_read %mem[%idx, %idx], %cf0 {permutation_map = affine_map<(d0, d1) -> (d1, d0)>} : memref<6x4xf32>, vector<4x6xf32> } : vector<6x4xi1> -> vector<4x6xf32>
  return %res : vector<4x6xf32>
}

// -----

// The broadcast dim is not in the mask, so the tiles at [0, j] and [2, j] slice
// the mask and the passthru at the same offset, [j].

// TargetShape is [2x2]
// ALL-LABEL: func @masked_transfer_read_broadcast_passthru_unroll(
//  ALL-SAME:     %[[MASK:[a-z0-9]+]]: vector<6xi1>, %[[PASS:[a-z0-9]+]]: vector<6xf32>
// Tile [0, 4]
//   ALL-DAG:   %[[M04:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [4], sizes = [2]
//   ALL-DAG:   %[[P04:.*]] = vector.extract_strided_slice %[[PASS]] offsets = [4], sizes = [2]
//   ALL-DAG:   %[[R04:.*]] = vector.mask %[[M04]], %[[P04]] { vector.transfer_read {{.*}} : memref<4x6xf32>, vector<2x2xf32> } : vector<2xi1> -> vector<2x2xf32>
//   ALL-DAG:   vector.insert_strided_slice %[[R04]], %{{.*}} offsets = [0, 4]
//
// Tile [2, 4]
//   ALL-DAG:   %[[M24:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [4], sizes = [2]
//   ALL-DAG:   %[[P24:.*]] = vector.extract_strided_slice %[[PASS]] offsets = [4], sizes = [2]
//   ALL-DAG:   %[[R24:.*]] = vector.mask %[[M24]], %[[P24]] { vector.transfer_read {{.*}} : memref<4x6xf32>, vector<2x2xf32> } : vector<2xi1> -> vector<2x2xf32>
//       ALL:   %[[RES:.*]] = vector.insert_strided_slice %[[R24]], %{{.*}} offsets = [2, 4]
//  ALL-NEXT:   return %[[RES]]
func.func @masked_transfer_read_broadcast_passthru_unroll(%mem : memref<4x6xf32>, %idx : index, %mask : vector<6xi1>, %pass : vector<6xf32>) -> vector<4x6xf32> {
  %cf0 = arith.constant 0.0 : f32
  %res = vector.mask %mask, %pass { vector.transfer_read %mem[%idx, %idx], %cf0 {permutation_map = affine_map<(d0, d1) -> (0, d1)>} : memref<4x6xf32>, vector<4x6xf32> } : vector<6xi1> -> vector<4x6xf32>
  return %res : vector<4x6xf32>
}

// -----

// The map ignores the source dim 1, and the mask is indexed by the source dims
// 0 and 2: the tile at [i, j] reads the mask at [j, i].

// TargetShape is [2x2]
// ALL-LABEL: func @masked_transfer_read_permutation_unused_dim_unroll(
//  ALL-SAME:     %[[MEM:.*]]: memref<6x3x4xf32>, %[[IDX:.*]]: index, %[[MASK:.*]]: vector<6x4xi1>
// Tile [0, 2]
//   ALL-DAG:   %[[M20:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [2, 0], sizes = [2, 2]
//   ALL-DAG:   %[[R02:.*]] = vector.mask %[[M20]] { vector.transfer_read %[[MEM]]
//   ALL-DAG:   vector.insert_strided_slice %[[R02]], %{{.*}} offsets = [0, 2]
//
// Tile [2, 4]
//   ALL-DAG:   %[[M42:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [4, 2], sizes = [2, 2]
//   ALL-DAG:   %[[R24:.*]] = vector.mask %[[M42]] { vector.transfer_read %[[MEM]]
//       ALL:   %[[RES:.*]] = vector.insert_strided_slice %[[R24]], %{{.*}} offsets = [2, 4]
//  ALL-NEXT:   return %[[RES]]
func.func @masked_transfer_read_permutation_unused_dim_unroll(%mem : memref<6x3x4xf32>, %idx : index, %mask : vector<6x4xi1>) -> vector<4x6xf32> {
  %cf0 = arith.constant 0.0 : f32
  %res = vector.mask %mask { vector.transfer_read %mem[%idx, %idx, %idx], %cf0 {permutation_map = affine_map<(d0, d1, d2) -> (d2, d0)>} : memref<6x3x4xf32>, vector<4x6xf32> } : vector<6x4xi1> -> vector<4x6xf32>
  return %res : vector<4x6xf32>
}

// -----

// A broadcast dim has no mask dim, so tiles that differ only in the broadcast
// dim get the same mask tile: the tile at [i, j] reads the mask at [j].

// TargetShape is [2x2]
// ALL-LABEL: func @masked_transfer_read_broadcast_unroll(
//  ALL-SAME:     %[[MEM:.*]]: memref<4x6xf32>, %[[IDX:.*]]: index, %[[MASK:.*]]: vector<6xi1>
// Tile [0, 2]
//   ALL-DAG:   %[[M2:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [2], sizes = [2]
//   ALL-DAG:   %[[R2:.*]] = vector.mask %[[M2]] { vector.transfer_read %[[MEM]]
//   ALL-DAG:   vector.insert_strided_slice %[[R2]], %{{.*}} offsets = [0, 2]
//
// Tile [0, 4]
//   ALL-DAG:   %[[M4:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [4], sizes = [2]
//   ALL-DAG:   %[[R4:.*]] = vector.mask %[[M4]] { vector.transfer_read %[[MEM]]
//   ALL-DAG:   vector.insert_strided_slice %[[R4]], %{{.*}} offsets = [0, 4]
//
// Tile [2, 4]
//
//       ALL:   %[[RES:.*]] = vector.insert_strided_slice %{{.*}}, %{{.*}} offsets = [2, 4]
//  ALL-NEXT:   return %[[RES]]
func.func @masked_transfer_read_broadcast_unroll(%mem : memref<4x6xf32>, %idx : index, %mask : vector<6xi1>) -> vector<4x6xf32> {
  %cf0 = arith.constant 0.0 : f32
  %res = vector.mask %mask { vector.transfer_read %mem[%idx, %idx], %cf0 {permutation_map = affine_map<(d0, d1) -> (0, d1)>} : memref<4x6xf32>, vector<4x6xf32> } : vector<6xi1> -> vector<4x6xf32>
  return %res : vector<4x6xf32>
}

// -----

// A fully broadcast read has a single-element mask that does not correspond to
// any vector dim, so every tile reads the same element under the whole mask.

// TargetShape is [2x2]
// ALL-LABEL: func @masked_transfer_read_full_broadcast_unroll(
//  ALL-SAME:     %[[MEM:.*]]: memref<4xf32>, %[[IDX:.*]]: index, %[[MASK:.*]]: vector<1xi1>
// ALL-COUNT-4:   vector.mask %[[MASK]] { vector.transfer_read %[[MEM]][%[[IDX]]]{{.*}} : memref<4xf32>, vector<2x2xf32> }
//          ALL:   %[[RES:.*]] = vector.insert_strided_slice %{{.*}}, %{{.*}} offsets = [2, 2]
//     ALL-NEXT:   return %[[RES]]
func.func @masked_transfer_read_full_broadcast_unroll(%mem : memref<4xf32>, %idx : index, %mask : vector<1xi1>) -> vector<4x4xf32> {
  %cf0 = arith.constant 0.0 : f32
  %res = vector.mask %mask { vector.transfer_read %mem[%idx], %cf0 {permutation_map = affine_map<(d0) -> (0, 0)>} : memref<4xf32>, vector<4x4xf32> } : vector<1xi1> -> vector<4x4xf32>
  return %res : vector<4x4xf32>
}

// -----

// A transposed broadcast: the vector dim 0 reads the source dim 1 and the
// vector dim 1 is broadcast, so the tile at [i, j] reads the mask at [i]. As
// the vector is square, taking the mask offset from the wrong vector dim would
// still give valid IR, so tile [2, 0] checks that it reads the mask at [2], not
// at [0].

// TargetShape is [2x2]
// ALL-LABEL: func @masked_transfer_read_transposed_broadcast_unroll(
//  ALL-SAME:     %[[MEM:.*]]: memref<4x4xf32>, %[[IDX:.*]]: index, %[[MASK:.*]]: vector<4xi1>
// Tile [2, 0]
//   ALL-DAG:   %[[M2:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [2], sizes = [2]
//   ALL-DAG:   %[[R2:.*]] = vector.mask %[[M2]] { vector.transfer_read %[[MEM]]
//   ALL-DAG:   vector.insert_strided_slice %[[R2]], %{{.*}} offsets = [2, 0]
//
// Tile [2, 2]
//
//       ALL:   %[[RES:.*]] = vector.insert_strided_slice %{{.*}}, %{{.*}} offsets = [2, 2]
//  ALL-NEXT:   return %[[RES]]
func.func @masked_transfer_read_transposed_broadcast_unroll(%mem : memref<4x4xf32>, %idx : index, %mask : vector<4xi1>) -> vector<4x4xf32> {
  %cf0 = arith.constant 0.0 : f32
  %res = vector.mask %mask { vector.transfer_read %mem[%idx, %idx], %cf0 {permutation_map = affine_map<(d0, d1) -> (d1, 0)>} : memref<4x4xf32>, vector<4x4xf32> } : vector<4xi1> -> vector<4x4xf32>
  return %res : vector<4x4xf32>
}

// -----

// TargetShape is [2x2]
// ALL-LABEL: func @masked_transfer_write_permutation_unroll(
//  ALL-SAME:     %[[MEM:.*]]: memref<6x4xf32>, %[[VEC:.*]]: vector<4x6xf32>, %[[IDX:.*]]: index, %[[MASK:.*]]: vector<6x4xi1>
// Tile [0, 2]
//   ALL-DAG:   %[[V1:.*]] = vector.extract_strided_slice %[[VEC]] offsets = [0, 2], sizes = [2, 2]
//   ALL-DAG:   %[[M1:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [2, 0], sizes = [2, 2]
//   ALL-DAG:   vector.mask %[[M1]] { vector.transfer_write %[[V1]], %[[MEM]]
//
// Tile [2, 4]
//       ALL:   %[[M3:.*]] = vector.extract_strided_slice %[[MASK]] offsets = [4, 2], sizes = [2, 2]
//       ALL:   vector.mask %[[M3]] { vector.transfer_write {{.*}}, %[[MEM]]
//  ALL-NEXT:   return
func.func @masked_transfer_write_permutation_unroll(%mem : memref<6x4xf32>, %vec : vector<4x6xf32>, %idx : index, %mask : vector<6x4xi1>) {
  vector.mask %mask { vector.transfer_write %vec, %mem[%idx, %idx] {permutation_map = affine_map<(d0, d1) -> (d1, d0)>} : vector<4x6xf32>, memref<6x4xf32> } : vector<6x4xi1>
  return
}

// -----

// Not supported yet: masked transfers with scalable vectors.

// TargetShape is [2x2]
// ALL-LABEL: func @negative_masked_transfer_write_scalable(
//  ALL-NEXT:   vector.mask %{{.*}} { vector.transfer_write {{.*}} : vector<4x[2]xf32>, memref<4x?xf32> }
//  ALL-NEXT:   return
func.func @negative_masked_transfer_write_scalable(%mem : memref<4x?xf32>, %vec : vector<4x[2]xf32>, %idx : index, %mask : vector<4x[2]xi1>) {
  vector.mask %mask { vector.transfer_write %vec, %mem[%idx, %idx] : vector<4x[2]xf32>, memref<4x?xf32> } : vector<4x[2]xi1>
  return
}

// -----

// TargetShape is [2x2]
// ALL-LABEL: func @negative_masked_transfer_read_scalable(
//       ALL:   %[[R:.*]] = vector.mask %{{.*}} { vector.transfer_read {{.*}} : memref<4x?xf32>, vector<4x[2]xf32> } : vector<4x[2]xi1> -> vector<4x[2]xf32>
//  ALL-NEXT:   return %[[R]]
func.func @negative_masked_transfer_read_scalable(%mem : memref<4x?xf32>, %idx : index, %mask : vector<4x[2]xi1>) -> vector<4x[2]xf32> {
  %cf0 = arith.constant 0.0 : f32
  %res = vector.mask %mask { vector.transfer_read %mem[%idx, %idx], %cf0 : memref<4x?xf32>, vector<4x[2]xf32> } : vector<4x[2]xi1> -> vector<4x[2]xf32>
  return %res : vector<4x[2]xf32>
}
