// RUN: mlir-opt %s --sparse-reinterpret-map -sparsification | FileCheck %s

#SV = #sparse_tensor.encoding<{ map = (d0) -> (d0 : compressed) }>

#trait = {
  indexing_maps = [
    affine_map<(i) -> (i)>, // A
    affine_map<(i) -> (i)>  // X (out)
  ],
  iterator_types = ["parallel"],
  doc = "X(i) = A(i) where A(i) >= thr"
}

module {
  // The select predicate guards the store of the selected value into the
  // dense output, rather than being stored itself.
  //
  // CHECK-LABEL: func.func @select_dense_out(
  // CHECK-SAME:    %[[A:.*]]: tensor<4xi64, #sparse{{[0-9]*}}>,
  // CHECK-SAME:    %[[THR:.*]]: i64) -> tensor<4xi64> {
  // CHECK-DAG:     %[[ZERO:.*]] = arith.constant 0 : i64
  // CHECK-DAG:     %[[VALS:.*]] = sparse_tensor.values %[[A]]
  // CHECK-DAG:     %[[OUT:.*]] = bufferization.to_buffer %{{.*}} : tensor<4xi64> to memref<4xi64>
  // CHECK:         linalg.fill ins(%[[ZERO]] : i64) outs(%[[OUT]] : memref<4xi64>)
  // CHECK:         scf.for %[[II:.*]] = %{{.*}} to %{{.*}} step %{{.*}} {
  // CHECK:           %[[I:.*]] = memref.load %{{.*}}[%[[II]]] : memref<?xindex>
  // CHECK:           %[[V:.*]] = memref.load %[[VALS]][%[[II]]] : memref<?xi64>
  // CHECK:           %[[P:.*]] = arith.cmpi uge, %[[V]], %[[THR]] : i64
  // CHECK:           scf.if %[[P]] {
  // CHECK:             memref.store %[[V]], %[[OUT]][%[[I]]] : memref<4xi64>
  // CHECK:           }
  // CHECK:         } {"Emitted from" = "linalg.generic"}
  // CHECK:         %[[R:.*]] = bufferization.to_tensor %[[OUT]] : memref<4xi64> to tensor<4xi64>
  // CHECK:         return %[[R]] : tensor<4xi64>
  func.func @select_dense_out(%arga: tensor<4xi64, #SV>,
                              %thr: i64) -> tensor<4xi64> {
    %init = tensor.empty() : tensor<4xi64>
    %0 = linalg.generic #trait
      ins(%arga : tensor<4xi64, #SV>)
      outs(%init : tensor<4xi64>) {
      ^bb0(%a: i64, %x: i64):
        %s = sparse_tensor.select %a : i64 {
          ^bb0(%v: i64):
            %keep = arith.cmpi uge, %v, %thr : i64
            sparse_tensor.yield %keep : i1
        }
        linalg.yield %s : i64
    } -> tensor<4xi64>
    return %0 : tensor<4xi64>
  }

  // CHECK-LABEL: func.func @select_sparse_out(
  // CHECK-SAME:    %[[A:.*]]: tensor<4xi64, #sparse{{[0-9]*}}>,
  // CHECK-SAME:    %[[THR:.*]]: i64) -> tensor<4xi64, #sparse{{[0-9]*}}> {
  // CHECK:         %[[VALS:.*]] = sparse_tensor.values %[[A]]
  // CHECK:         scf.for %[[II:.*]] = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[T:.*]] = %{{.*}}) -> (tensor<4xi64, #sparse{{[0-9]*}}>) {
  // CHECK:           %[[I:.*]] = memref.load %{{.*}}[%[[II]]] : memref<?xindex>
  // CHECK:           %[[V:.*]] = memref.load %[[VALS]][%[[II]]] : memref<?xi64>
  // CHECK:           %[[P:.*]] = arith.cmpi uge, %[[V]], %[[THR]] : i64
  // CHECK:           %[[IF:.*]] = scf.if %[[P]] -> (tensor<4xi64, #sparse{{[0-9]*}}>) {
  // CHECK:             %[[INS:.*]] = tensor.insert %[[V]] into %[[T]][%[[I]]] : tensor<4xi64, #sparse{{[0-9]*}}>
  // CHECK:             scf.yield %[[INS]] : tensor<4xi64, #sparse{{[0-9]*}}>
  // CHECK:           } else {
  // CHECK:             scf.yield %[[T]] : tensor<4xi64, #sparse{{[0-9]*}}>
  // CHECK:           }
  // CHECK:           scf.yield %[[IF]] : tensor<4xi64, #sparse{{[0-9]*}}>
  // CHECK:         } {"Emitted from" = "linalg.generic"}
  // CHECK:         %[[R:.*]] = sparse_tensor.load %{{.*}} hasInserts : tensor<4xi64, #sparse{{[0-9]*}}>
  // CHECK:         return %[[R]] : tensor<4xi64, #sparse{{[0-9]*}}>
  func.func @select_sparse_out(%arga: tensor<4xi64, #SV>,
                               %thr: i64) -> tensor<4xi64, #SV> {
    %init = tensor.empty() : tensor<4xi64, #SV>
    %0 = linalg.generic #trait
      ins(%arga : tensor<4xi64, #SV>)
      outs(%init : tensor<4xi64, #SV>) {
      ^bb0(%a: i64, %x: i64):
        %s = sparse_tensor.select %a : i64 {
          ^bb0(%v: i64):
            %keep = arith.cmpi uge, %v, %thr : i64
            sparse_tensor.yield %keep : i1
        }
        linalg.yield %s : i64
    } -> tensor<4xi64, #SV>
    return %0 : tensor<4xi64, #SV>
  }
}
