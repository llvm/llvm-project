// RUN: mlir-opt -test-linalg-decompose-ops -cse -split-input-file %s | FileCheck %s
// RUN: mlir-opt -test-linalg-decompose-ops=remove-dead-args-and-results -cse -split-input-file %s | FileCheck %s --check-prefix=CANONICALIZECHECK

func.func @simple_op(%arg0 : tensor<?x?xf32>, %arg1 : tensor<?xf32>, %arg2 : tensor<?xf32>)
    -> (tensor<?x?xf32>, tensor<?x?xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %d0 = tensor.dim %arg0, %c0 : tensor<?x?xf32>
  %d1 = tensor.dim %arg0, %c1 : tensor<?x?xf32>
  %init1 = tensor.empty(%d1, %d0) : tensor<?x?xf32>
  %init2 = tensor.empty(%d0, %d1) : tensor<?x?xf32>
  %result:2 = linalg.generic {
    indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>,
                     affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1, d0)>,
                     affine_map<(d0, d1) -> (d0, d1)>],
    iterator_types = ["parallel", "parallel"]}
    ins(%arg0, %arg1, %arg2 : tensor<?x?xf32>, tensor<?xf32>, tensor<?xf32>)
    outs(%init1, %init2 : tensor<?x?xf32>, tensor<?x?xf32>) {
    ^bb0(%b0 : f32, %b1 : f32, %b2 : f32, %b3 : f32, %b4 : f32) :
      %0 = arith.addf %b0, %b1 : f32
      %1 = arith.mulf %0, %b2 : f32
      linalg.yield %0, %1 : f32, f32
    } -> (tensor<?x?xf32>, tensor<?x?xf32>)
  return %result#0, %result#1 : tensor<?x?xf32>, tensor<?x?xf32>
}
//  CHECK-DAG: #[[MAP0:.+]] = affine_map<(d0, d1) -> (d0, d1)>
//  CHECK-DAG: #[[MAP1:.+]] = affine_map<(d0, d1) -> (d0)>
//  CHECK-DAG: #[[MAP2:.+]] = affine_map<(d0, d1) -> (d1)>
//  CHECK-DAG: #[[MAP3:.+]] = affine_map<(d0, d1) -> (d1, d0)>
//      CHECK: func @simple_op(
// CHECK-SAME:     %[[ARG0:[a-zA-Z0-9_]+]]: tensor<?x?xf32>
// CHECK-SAME:     %[[ARG1:[a-zA-Z0-9_]+]]: tensor<?xf32>
// CHECK-SAME:     %[[ARG2:[a-zA-Z0-9_]+]]: tensor<?xf32>
//  CHECK-DAG:   %[[C0:.+]] = arith.constant 0 : index
//  CHECK-DAG:   %[[C1:.+]] = arith.constant 1 : index
//  CHECK-DAG:   %[[D0:.+]] = tensor.dim %[[ARG0]], %[[C0]]
//  CHECK-DAG:   %[[D1:.+]] = tensor.dim %[[ARG0]], %[[C1]]
//  CHECK-DAG:   %[[INIT1:.+]] = tensor.empty(%[[D1]], %[[D0]])
//  CHECK-DAG:   %[[INIT2:.+]] = tensor.empty(%[[D0]], %[[D1]])
//  CHECK-DAG:   %[[GENERIC1:.+]]:3 = linalg.generic
// CHECK-SAME:       [#[[MAP0]], #[[MAP1]], #[[MAP2]], #[[MAP3]], #[[MAP0]], #[[MAP3]]]
// CHECK-SAME:       ["parallel", "parallel"]
// CHECK-SAME:       ins(%[[ARG0]], %[[ARG1]], %[[ARG2]] :
// CHECK-SAME:       outs(%[[INIT1]], %[[INIT2]], %[[INIT1]] :
// CHECK-NEXT:   ^bb0(
// CHECK-SAME:       %[[B0:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[B1:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[B2:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[B3:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[B4:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[B5:[a-zA-Z0-9_]+]]: f32):
// CHECK-NEXT:     %[[S0:.+]] = arith.addf %[[B0]], %[[B1]]
// CHECK-NEXT:     linalg.yield %[[S0]], %{{[a-zA-Z0-9_]+}}, %[[S0]]
//      CHECK:   %[[GENERIC2:.+]]:2 = linalg.generic
// CHECK-SAME:       [#[[MAP0]], #[[MAP1]], #[[MAP2]], #[[MAP3]], #[[MAP3]], #[[MAP0]]]
// CHECK-SAME:       ["parallel", "parallel"]
// CHECK-SAME:       ins(%[[ARG0]], %[[ARG1]], %[[ARG2]], %[[GENERIC1]]#2 :
// CHECK-SAME:       outs(%[[INIT1]], %[[INIT2]] :
// CHECK-NEXT:   ^bb0(
// CHECK-SAME:       %[[B6:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[B7:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[B8:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[B9:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[B10:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[B11:[a-zA-Z0-9_]+]]: f32):
// CHECK-NEXT:     %[[S1:.+]] = arith.mulf %[[B9]], %[[B8]]
// CHECK-NEXT:     linalg.yield %[[B9]], %[[S1]]
//      CHECK:   return %[[GENERIC1]]#0, %[[GENERIC2]]#1

// With cse + canonicalization

//  CANONICALIZECHECK-DAG: #[[MAP0:.+]] = affine_map<(d0, d1) -> (d0, d1)>
//  CANONICALIZECHECK-DAG: #[[MAP1:.+]] = affine_map<(d0, d1) -> (d0)>
//  CANONICALIZECHECK-DAG: #[[MAP2:.+]] = affine_map<(d0, d1) -> (d1, d0)>
//  CANONICALIZECHECK-DAG: #[[MAP3:.+]] = affine_map<(d0, d1) -> (d1)>
//      CANONICALIZECHECK: func @simple_op(
// CANONICALIZECHECK-SAME:     %[[ARG0:[a-zA-Z0-9_]+]]: tensor<?x?xf32>
// CANONICALIZECHECK-SAME:     %[[ARG1:[a-zA-Z0-9_]+]]: tensor<?xf32>
// CANONICALIZECHECK-SAME:     %[[ARG2:[a-zA-Z0-9_]+]]: tensor<?xf32>
//  CANONICALIZECHECK-DAG:   %[[C0:.+]] = arith.constant 0 : index
//  CANONICALIZECHECK-DAG:   %[[C1:.+]] = arith.constant 1 : index
//  CANONICALIZECHECK-DAG:   %[[D0:.+]] = tensor.dim %[[ARG0]], %[[C0]]
//  CANONICALIZECHECK-DAG:   %[[D1:.+]] = tensor.dim %[[ARG0]], %[[C1]]
//  CANONICALIZECHECK-DAG:   %[[INIT1:.+]] = tensor.empty(%[[D1]], %[[D0]])
//  CANONICALIZECHECK-DAG:   %[[INIT2:.+]] = tensor.empty(%[[D0]], %[[D1]])
//  CANONICALIZECHECK-DAG:   %[[GENERIC1:.+]] = linalg.generic
// CANONICALIZECHECK-SAME:       [#[[MAP0]], #[[MAP1]], #[[MAP2]]]
// CANONICALIZECHECK-SAME:       ["parallel", "parallel"]
// CANONICALIZECHECK-SAME:       ins(%[[ARG0]], %[[ARG1]] :
// CANONICALIZECHECK-SAME:       outs(%[[INIT1]] :
// CANONICALIZECHECK-NEXT:   ^bb0(
// CANONICALIZECHECK-SAME:       %[[B0:[a-zA-Z0-9_]+]]: f32
// CANONICALIZECHECK-SAME:       %[[B1:[a-zA-Z0-9_]+]]: f32
// CANONICALIZECHECK-SAME:       %[[B2:[a-zA-Z0-9_]+]]: f32):
// CANONICALIZECHECK-NEXT:     %[[S0:.+]] = arith.addf %[[B0]], %[[B1]]
// CANONICALIZECHECK-NEXT:     linalg.yield %[[S0]]
//      CANONICALIZECHECK:   %[[GENERIC2:.+]] = linalg.generic
// CANONICALIZECHECK-SAME:       [#[[MAP3]], #[[MAP2]], #[[MAP0]]]
// CANONICALIZECHECK-SAME:       ["parallel", "parallel"]
// CANONICALIZECHECK-SAME:       ins(%[[ARG2]], %[[GENERIC1]] :
// CANONICALIZECHECK-SAME:       outs(%[[INIT2]] :
// CANONICALIZECHECK-NEXT:   ^bb0(
// CANONICALIZECHECK-SAME:       %[[B3:[a-zA-Z0-9_]+]]: f32
// CANONICALIZECHECK-SAME:       %[[B4:[a-zA-Z0-9_]+]]: f32
// CANONICALIZECHECK-SAME:       %[[B5:[a-zA-Z0-9_]+]]: f32):
// CANONICALIZECHECK-NEXT:     %[[S1:.+]] = arith.mulf %[[B4]], %[[B3]]
// CANONICALIZECHECK-NEXT:     linalg.yield %[[S1]]
//      CANONICALIZECHECK:   return %[[GENERIC1]], %[[GENERIC2]]


// -----

func.func @simple_op_permuted_outputs(%arg0 : tensor<?x?xf32>, %arg1 : tensor<?xf32>, %arg2 : tensor<?xf32>)
    -> (tensor<?x?xf32>, tensor<?x?xf32>, tensor<?x?xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %d0 = tensor.dim %arg0, %c0 : tensor<?x?xf32>
  %d1 = tensor.dim %arg0, %c1 : tensor<?x?xf32>
  %init1 = tensor.empty(%d1, %d0) : tensor<?x?xf32>
  %init2 = tensor.empty(%d0, %d1) : tensor<?x?xf32>
  %result:3 = linalg.generic {
    indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>,
                     affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d1, d0)>,
                     affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
    iterator_types = ["parallel", "parallel"]}
    ins(%arg0, %arg1, %arg2 : tensor<?x?xf32>, tensor<?xf32>, tensor<?xf32>)
    outs(%init1, %init2, %init2 : tensor<?x?xf32>, tensor<?x?xf32>, tensor<?x?xf32>) {
    ^bb0(%b0 : f32, %b1 : f32, %b2 : f32, %b3 : f32, %b4 : f32, %b5 : f32) :
      %0 = arith.addf %b0, %b1 : f32
      %1 = arith.mulf %0, %b2 : f32
      linalg.yield %0, %1, %0 : f32, f32, f32
    } -> (tensor<?x?xf32>, tensor<?x?xf32>, tensor<?x?xf32>)
  return %result#0, %result#1, %result#2 : tensor<?x?xf32>, tensor<?x?xf32>, tensor<?x?xf32>
}
//  CHECK-DAG: #[[MAP0:.+]] = affine_map<(d0, d1) -> (d0, d1)>
//  CHECK-DAG: #[[MAP1:.+]] = affine_map<(d0, d1) -> (d0)>
//  CHECK-DAG: #[[MAP2:.+]] = affine_map<(d0, d1) -> (d1)>
//  CHECK-DAG: #[[MAP3:.+]] = affine_map<(d0, d1) -> (d1, d0)>
//      CHECK: func @simple_op_permuted_outputs(
// CHECK-SAME:     %[[ARG0:[a-zA-Z0-9_]+]]: tensor<?x?xf32>
// CHECK-SAME:     %[[ARG1:[a-zA-Z0-9_]+]]: tensor<?xf32>
// CHECK-SAME:     %[[ARG2:[a-zA-Z0-9_]+]]: tensor<?xf32>
//  CHECK-DAG:   %[[C0:.+]] = arith.constant 0 : index
//  CHECK-DAG:   %[[C1:.+]] = arith.constant 1 : index
//  CHECK-DAG:   %[[D0:.+]] = tensor.dim %[[ARG0]], %[[C0]]
//  CHECK-DAG:   %[[D1:.+]] = tensor.dim %[[ARG0]], %[[C1]]
//  CHECK-DAG:   %[[INIT1:.+]] = tensor.empty(%[[D1]], %[[D0]])
//  CHECK-DAG:   %[[INIT2:.+]] = tensor.empty(%[[D0]], %[[D1]])
//  CHECK-DAG:   %[[GENERIC1:.+]]:4 = linalg.generic
// CHECK-SAME:       [#[[MAP0]], #[[MAP1]], #[[MAP2]], #[[MAP3]], #[[MAP0]], #[[MAP0]], #[[MAP3]]]
// CHECK-SAME:       ["parallel", "parallel"]
// CHECK-SAME:       ins(%[[ARG0]], %[[ARG1]], %[[ARG2]] :
// CHECK-SAME:       outs(%[[INIT1]], %[[INIT2]], %[[INIT2]], %[[INIT1]] :
// CHECK-NEXT:   ^bb0(
// CHECK-SAME:       %[[B0:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[B1:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[B2:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[B3:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[B4:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[B5:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[B6:[a-zA-Z0-9_]+]]: f32):
// CHECK-NEXT:     %[[S0:.+]] = arith.addf %[[B0]], %[[B1]]
// CHECK-NEXT:     linalg.yield %[[S0]], %{{[a-zA-Z0-9_]+}}, %[[S0]]
//      CHECK:   %[[GENERIC2:.+]]:3 = linalg.generic
// CHECK-SAME:       [#[[MAP0]], #[[MAP1]], #[[MAP2]], #[[MAP3]], #[[MAP3]], #[[MAP0]], #[[MAP0]]]
// CHECK-SAME:       ["parallel", "parallel"]
// CHECK-SAME:       ins(%[[ARG0]], %[[ARG1]], %[[ARG2]], %[[GENERIC1]]#3 :
// CHECK-SAME:       outs(%[[INIT1]], %[[INIT2]], %[[INIT2]] :
// CHECK-NEXT:   ^bb0(
// CHECK-SAME:       %[[B7:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[B8:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[B9:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[B10:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[B11:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[B12:[a-zA-Z0-9_]+]]: f32):
// CHECK-NEXT:     %[[S1:.+]] = arith.mulf %[[B10]], %[[B9]]
// CHECK-NEXT:     linalg.yield %[[B10]], %[[S1]], %[[B10]]
//      CHECK:   return %[[GENERIC1]]#0, %[[GENERIC2]]#1, %[[GENERIC1]]#2

//  CANONICALIZECHECK-DAG: #[[MAP0:.+]] = affine_map<(d0, d1) -> (d0, d1)>
//  CANONICALIZECHECK-DAG: #[[MAP1:.+]] = affine_map<(d0, d1) -> (d0)>
//  CANONICALIZECHECK-DAG: #[[MAP2:.+]] = affine_map<(d0, d1) -> (d1, d0)>
//  CANONICALIZECHECK-DAG: #[[MAP3:.+]] = affine_map<(d0, d1) -> (d1)>
//      CANONICALIZECHECK: func @simple_op_permuted_outputs(
// CANONICALIZECHECK-SAME:     %[[ARG0:[a-zA-Z0-9_]+]]: tensor<?x?xf32>
// CANONICALIZECHECK-SAME:     %[[ARG1:[a-zA-Z0-9_]+]]: tensor<?xf32>
// CANONICALIZECHECK-SAME:     %[[ARG2:[a-zA-Z0-9_]+]]: tensor<?xf32>
//  CANONICALIZECHECK-DAG:   %[[C0:.+]] = arith.constant 0 : index
//  CANONICALIZECHECK-DAG:   %[[C1:.+]] = arith.constant 1 : index
//  CANONICALIZECHECK-DAG:   %[[D0:.+]] = tensor.dim %[[ARG0]], %[[C0]]
//  CANONICALIZECHECK-DAG:   %[[D1:.+]] = tensor.dim %[[ARG0]], %[[C1]]
//  CANONICALIZECHECK-DAG:   %[[INIT1:.+]] = tensor.empty(%[[D1]], %[[D0]])
//  CANONICALIZECHECK-DAG:   %[[INIT2:.+]] = tensor.empty(%[[D0]], %[[D1]])
//  CANONICALIZECHECK-DAG:   %[[GENERIC1:.+]]:2 = linalg.generic
// CANONICALIZECHECK-SAME:       [#[[MAP0]], #[[MAP1]], #[[MAP2]], #[[MAP0]]]
// CANONICALIZECHECK-SAME:       ["parallel", "parallel"]
// CANONICALIZECHECK-SAME:       ins(%[[ARG0]], %[[ARG1]] :
// CANONICALIZECHECK-SAME:       outs(%[[INIT1]], %[[INIT2]] :
// CANONICALIZECHECK-NEXT:   ^bb0(
// CANONICALIZECHECK-SAME:       %[[B0:[a-zA-Z0-9_]+]]: f32
// CANONICALIZECHECK-SAME:       %[[B1:[a-zA-Z0-9_]+]]: f32
// CANONICALIZECHECK-SAME:       %[[B2:[a-zA-Z0-9_]+]]: f32):
// CANONICALIZECHECK-NEXT:     %[[S0:.+]] = arith.addf %[[B0]], %[[B1]]
// CANONICALIZECHECK-NEXT:     linalg.yield %[[S0]], %[[S0]]
//      CANONICALIZECHECK:   %[[GENERIC2:.+]] = linalg.generic
// CANONICALIZECHECK-SAME:       [#[[MAP3]], #[[MAP2]], #[[MAP0]]]
// CANONICALIZECHECK-SAME:       ["parallel", "parallel"]
// CANONICALIZECHECK-SAME:       ins(%[[ARG2]], %[[GENERIC1]]#0 :
// CANONICALIZECHECK-SAME:       outs(%[[INIT2]] :
// CANONICALIZECHECK-NEXT:   ^bb0(
// CANONICALIZECHECK-SAME:       %[[B4:[a-zA-Z0-9_]+]]: f32
// CANONICALIZECHECK-SAME:       %[[B5:[a-zA-Z0-9_]+]]: f32
// CANONICALIZECHECK-SAME:       %[[B6:[a-zA-Z0-9_]+]]: f32):
// CANONICALIZECHECK-NEXT:     %[[S1:.+]] = arith.mulf %[[B5]], %[[B4]]
// CANONICALIZECHECK-NEXT:     linalg.yield %[[S1]]
//      CANONICALIZECHECK:   return %[[GENERIC1]]#0, %[[GENERIC2]], %[[GENERIC1]]#1

// -----

#map0 = affine_map<(d0, d1) -> (d0, d1)>
#map1 = affine_map<(d0, d1) -> (d0)>
#map2 = affine_map<(d0, d1) -> (d1, d0)>
func.func @multi_statement(%arg0 : tensor<10x20xf32>, %arg1 : tensor<10xi32>) -> tensor<20x10xf64> {
  %init = tensor.empty() : tensor<20x10xf64>
  %0 = linalg.generic {
    indexing_maps = [#map0, #map1, #map2],
    iterator_types = ["parallel", "parallel"]}
    ins(%arg0, %arg1 : tensor<10x20xf32>, tensor<10xi32>)
    outs(%init : tensor<20x10xf64>) {
    ^bb0(%b0 : f32, %b1 : i32, %b2 : f64):
      %1 = arith.sitofp %b1 : i32 to f64
      %2 = arith.extf %b0 : f32 to f64
      %3 = arith.addf %1, %2 : f64
      linalg.yield %3 : f64
    } -> tensor<20x10xf64>
  return %0 : tensor<20x10xf64>
}

//  CHECK-DAG: #[[MAP0:.+]] = affine_map<(d0, d1) -> (d0, d1)>
//  CHECK-DAG: #[[MAP1:.+]] = affine_map<(d0, d1) -> (d0)>
//  CHECK-DAG: #[[MAP2:.+]] = affine_map<(d0, d1) -> (d1, d0)>
//      CHECK: func @multi_statement(
// CHECK-SAME:     %[[ARG0:.+]]: tensor<10x20xf32>
// CHECK-SAME:     %[[ARG1:.+]]: tensor<10xi32>)
//  CHECK-DAG:   %[[INIT0:.+]] = tensor.empty() : tensor<20x10xf64>
//  CHECK-DAG:   %[[INIT1:.+]] = tensor.empty() : tensor<10x20xf64>
//      CHECK:   %[[GENERIC0:.+]]:2 = linalg.generic
// CHECK-SAME:       indexing_maps = [#[[MAP0]], #[[MAP1]], #[[MAP2]], #[[MAP0]]]
// CHECK-SAME:       iterator_types = ["parallel", "parallel"]
// CHECK-SAME:       ins(%[[ARG0]], %[[ARG1]] :
// CHECK-SAME:       outs(%[[INIT0]], %[[INIT1]] :
// CHECK-NEXT:     ^bb0(
// CHECK-SAME:         %[[B0:.+]]: f32
// CHECK-SAME:         %[[B1:.+]]: i32
// CHECK-SAME:         %[[B2:[a-zA-Z0-9_]+]]: f64
// CHECK-SAME:         %[[B3:.+]]: f64
// CHECK-NEXT:       %[[S0:.+]] = arith.sitofp %[[B1]] : i32 to f64
// CHECK-NEXT:       linalg.yield %{{.+}}, %[[S0]]
//      CHECK:   %[[GENERIC1:.+]]:2 = linalg.generic
// CHECK-SAME:       indexing_maps = [#[[MAP0]], #[[MAP1]], #[[MAP0]], #[[MAP2]], #[[MAP0]]]
// CHECK-SAME:       iterator_types = ["parallel", "parallel"]
// CHECK-SAME:       ins(%[[ARG0]], %[[ARG1]], %[[GENERIC0]]#1 :
// CHECK-SAME:       outs(%[[INIT0]], %[[INIT1]] :
// CHECK-NEXT:     ^bb0(
// CHECK-SAME:         %[[B4:.+]]: f32
// CHECK-SAME:         %[[B5:.+]]: i32
// CHECK-SAME:         %[[B6:[a-zA-Z0-9_]+]]: f64
// CHECK-SAME:         %[[B7:[a-zA-Z0-9_]+]]: f64
// CHECK-SAME:         %[[B8:.+]]: f64
// CHECK-NEXT:       %[[S1:.+]] = arith.extf %[[B4]] : f32 to f64
// CHECK-NEXT:       linalg.yield %{{.+}}, %[[S1]]
//      CHECK:   %[[GENERIC2:.+]] = linalg.generic
// CHECK-SAME:       indexing_maps = [#[[MAP0]], #[[MAP1]], #[[MAP0]], #[[MAP0]], #[[MAP2]]]
// CHECK-SAME:       iterator_types = ["parallel", "parallel"]
// CHECK-SAME:       ins(%[[ARG0]], %[[ARG1]], %[[GENERIC0]]#1, %[[GENERIC1]]#1 :
// CHECK-SAME:       outs(%[[INIT0]] :
// CHECK-NEXT:     ^bb0(
// CHECK-SAME:         %[[B9:.+]]: f32
// CHECK-SAME:         %[[B10:.+]]: i32
// CHECK-SAME:         %[[B11:[a-zA-Z0-9_]+]]: f64
// CHECK-SAME:         %[[B12:[a-zA-Z0-9_]+]]: f64
// CHECK-SAME:         %[[B13:.+]]: f64
// CHECK-NEXT:       %[[S2:.+]] = arith.addf %[[B11]], %[[B12]] : f64
// CHECK-NEXT:       linalg.yield %[[S2]]
//      CHECK:   return %[[GENERIC2]]

//  CANONICALIZECHECK-DAG: #[[MAP0:.+]] = affine_map<(d0, d1) -> (d0)>
//  CANONICALIZECHECK-DAG: #[[MAP1:.+]] = affine_map<(d0, d1) -> (d0, d1)>
//  CANONICALIZECHECK-DAG: #[[MAP2:.+]] = affine_map<(d0, d1) -> (d1, d0)>
//      CANONICALIZECHECK: func @multi_statement(
// CANONICALIZECHECK-SAME:     %[[ARG0:.+]]: tensor<10x20xf32>
// CANONICALIZECHECK-SAME:     %[[ARG1:.+]]: tensor<10xi32>)
//  CANONICALIZECHECK-DAG:   %[[INIT0:.+]] = tensor.empty() : tensor<20x10xf64>
//  CANONICALIZECHECK-DAG:   %[[INIT1:.+]] = tensor.empty() : tensor<10x20xf64>
//      CANONICALIZECHECK:   %[[GENERIC0:.+]] = linalg.generic
// CANONICALIZECHECK-SAME:       indexing_maps = [#[[MAP0]], #[[MAP1]]]
// CANONICALIZECHECK-SAME:       iterator_types = ["parallel", "parallel"]
// CANONICALIZECHECK-SAME:       ins(%[[ARG1]] :
// CANONICALIZECHECK-SAME:       outs(%[[INIT1]] :
// CANONICALIZECHECK-NEXT:     ^bb0(
// CANONICALIZECHECK-SAME:         %[[B0:.+]]: i32
// CANONICALIZECHECK-SAME:         %[[B1:.+]]: f64
// CANONICALIZECHECK-NEXT:       %[[S0:.+]] = arith.sitofp %[[B0]] : i32 to f64
// CANONICALIZECHECK-NEXT:       linalg.yield %[[S0]]
//      CANONICALIZECHECK:   %[[GENERIC1:.+]] = linalg.generic
// CANONICALIZECHECK-SAME:       indexing_maps = [#[[MAP1]], #[[MAP1]]]
// CANONICALIZECHECK-SAME:       iterator_types = ["parallel", "parallel"]
// CANONICALIZECHECK-SAME:       ins(%[[ARG0]] :
// CANONICALIZECHECK-SAME:       outs(%[[INIT1]] :
// CANONICALIZECHECK-NEXT:     ^bb0(
// CANONICALIZECHECK-SAME:         %[[B2:.+]]: f32
// CANONICALIZECHECK-SAME:         %[[B3:.+]]: f64
// CANONICALIZECHECK-NEXT:       %[[S1:.+]] = arith.extf %[[B2]] : f32 to f64
// CANONICALIZECHECK-NEXT:       linalg.yield %[[S1]]
//      CANONICALIZECHECK:   %[[GENERIC2:.+]] = linalg.generic
// CANONICALIZECHECK-SAME:       indexing_maps = [#[[MAP1]], #[[MAP1]], #[[MAP2]]]
// CANONICALIZECHECK-SAME:       iterator_types = ["parallel", "parallel"]
// CANONICALIZECHECK-SAME:       ins(%[[GENERIC0]], %[[GENERIC1]] :
// CANONICALIZECHECK-SAME:       outs(%[[INIT0]] :
// CANONICALIZECHECK-NEXT:     ^bb0(
// CANONICALIZECHECK-SAME:         %[[B4:[a-zA-Z0-9_]+]]: f64
// CANONICALIZECHECK-SAME:         %[[B5:[a-zA-Z0-9_]+]]: f64
// CANONICALIZECHECK-SAME:         %[[B6:.+]]: f64
// CANONICALIZECHECK-NEXT:       %[[S2:.+]] = arith.addf %[[B4]], %[[B5]] : f64
// CANONICALIZECHECK-NEXT:       linalg.yield %[[S2]]
//      CANONICALIZECHECK:   return %[[GENERIC2]]

// -----

#map0 = affine_map<(d0, d1) -> (d0)>
#map1 = affine_map<(d0, d1) -> (d1)>
#map2 = affine_map<(d0, d1) -> (d0, d1)>
#map3 = affine_map<(d0, d1) -> (d1, d0)>
func.func @destination_passing_style(
    %arg0 : tensor<?xf32>, %arg1 : tensor<?xf32>,
    %arg2 : tensor<?x?xf32>, %arg3 : tensor<?x?xf32>)
    -> (tensor<?x?xf32>, tensor<?x?xf32>) {
  %0:2 = linalg.generic {
      indexing_maps = [#map0, #map1, #map2, #map3],
      iterator_types = ["parallel", "parallel"]}
      ins(%arg0, %arg1 : tensor<?xf32>, tensor<?xf32>)
      outs(%arg2, %arg3 : tensor<?x?xf32>, tensor<?x?xf32>) {
      ^bb0(%b0 : f32, %b1 : f32, %b2 : f32, %b3 : f32) :
        %1 = arith.addf %b0, %b2 : f32
        %2 = arith.mulf %b1, %b3 : f32
        linalg.yield %1, %2 : f32, f32
    } -> (tensor<?x?xf32>, tensor<?x?xf32>)
  return %0#0, %0#1 : tensor<?x?xf32>, tensor<?x?xf32>
}
//  CHECK-DAG: #[[MAP0:.+]] = affine_map<(d0, d1) -> (d0)>
//  CHECK-DAG: #[[MAP1:.+]] = affine_map<(d0, d1) -> (d1)>
//  CHECK-DAG: #[[MAP2:.+]] = affine_map<(d0, d1) -> (d0, d1)>
//  CHECK-DAG: #[[MAP3:.+]] = affine_map<(d0, d1) -> (d1, d0)>
//      CHECK: func.func @destination_passing_style(
// CHECK-SAME:     %[[ARG0:[a-zA-Z0-9_]+]]: tensor<?xf32>
// CHECK-SAME:     %[[ARG1:[a-zA-Z0-9_]+]]: tensor<?xf32>
// CHECK-SAME:     %[[ARG2:[a-zA-Z0-9_]+]]: tensor<?x?xf32>
// CHECK-SAME:     %[[ARG3:[a-zA-Z0-9_]+]]: tensor<?x?xf32>)
//      CHECK:   %[[GENERIC1:.+]]:3 = linalg.generic
// CHECK-SAME:       indexing_maps = [#[[MAP0]], #[[MAP1]], #[[MAP2]], #[[MAP3]], #[[MAP2]]]
// CHECK-SAME:       iterator_types = ["parallel", "parallel"]
// CHECK-SAME:       ins(%[[ARG0]], %[[ARG1]] :
// CHECK-SAME:       outs(%[[ARG2]], %[[ARG3]], %[[ARG2]] :
// CHECK-NEXT:   ^bb0(
// CHECK-SAME:       %[[ARG4:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[ARG5:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[ARG6:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[ARG7:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[ARG8:[a-zA-Z0-9_]+]]: f32
// CHECK-NEXT:     %[[S1:.+]] = arith.addf %[[ARG4]], %[[ARG6]]
// CHECK-NEXT:     linalg.yield %[[S1]], %{{.+}}, %[[S1]]
//      CHECK:   %[[GENERIC2:.+]]:2 = linalg.generic
// CHECK-SAME:       indexing_maps = [#[[MAP0]], #[[MAP1]], #[[MAP2]], #[[MAP2]], #[[MAP3]]]
// CHECK-SAME:       iterator_types = ["parallel", "parallel"]
// CHECK-SAME:       ins(%[[ARG0]], %[[ARG1]], %[[GENERIC1]]#2 :
// CHECK-SAME:       outs(%[[ARG2]], %[[ARG3]] :
// CHECK-NEXT:   ^bb0(
// CHECK-SAME:       %[[ARG9:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[ARG10:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[ARG11:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[ARG12:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[ARG13:[a-zA-Z0-9_]+]]: f32
// CHECK-NEXT:     %[[S2:.+]] = arith.mulf %[[ARG10]], %[[ARG13]]
// CHECK-NEXT:     linalg.yield %[[ARG11]], %[[S2]]
//      CHECK:   return %[[GENERIC1]]#0, %[[GENERIC2]]#1

//  CANONICALIZECHECK-DAG: #[[MAP0:.+]] = affine_map<(d0, d1) -> (d0)>
//  CANONICALIZECHECK-DAG: #[[MAP1:.+]] = affine_map<(d0, d1) -> (d0, d1)>
//  CANONICALIZECHECK-DAG: #[[MAP2:.+]] = affine_map<(d0, d1) -> (d1)>
//  CANONICALIZECHECK-DAG: #[[MAP3:.+]] = affine_map<(d0, d1) -> (d1, d0)>
//      CANONICALIZECHECK: func.func @destination_passing_style(
// CANONICALIZECHECK-SAME:     %[[ARG0:[a-zA-Z0-9_]+]]: tensor<?xf32>
// CANONICALIZECHECK-SAME:     %[[ARG1:[a-zA-Z0-9_]+]]: tensor<?xf32>
// CANONICALIZECHECK-SAME:     %[[ARG2:[a-zA-Z0-9_]+]]: tensor<?x?xf32>
// CANONICALIZECHECK-SAME:     %[[ARG3:[a-zA-Z0-9_]+]]: tensor<?x?xf32>)
//      CANONICALIZECHECK:   %[[GENERIC1:.+]] = linalg.generic
// CANONICALIZECHECK-SAME:       indexing_maps = [#[[MAP0]], #[[MAP1]]]
// CANONICALIZECHECK-SAME:       iterator_types = ["parallel", "parallel"]
// CANONICALIZECHECK-SAME:       ins(%[[ARG0]] :
// CANONICALIZECHECK-SAME:       outs(%[[ARG2]] :
// CANONICALIZECHECK-NEXT:   ^bb0(
// CANONICALIZECHECK-SAME:       %[[ARG4:[a-zA-Z0-9_]+]]: f32
// CANONICALIZECHECK-SAME:       %[[ARG5:[a-zA-Z0-9_]+]]: f32
// CANONICALIZECHECK-NEXT:     %[[S1:.+]] = arith.addf %[[ARG4]], %[[ARG5]]
// CANONICALIZECHECK-NEXT:     linalg.yield %[[S1]]
//      CANONICALIZECHECK:   %[[GENERIC2:.+]] = linalg.generic
// CANONICALIZECHECK-SAME:       indexing_maps = [#[[MAP2]], #[[MAP3]]]
// CANONICALIZECHECK-SAME:       iterator_types = ["parallel", "parallel"]
// CANONICALIZECHECK-SAME:       ins(%[[ARG1]] :
// CANONICALIZECHECK-SAME:       outs(%[[ARG3]] :
// CANONICALIZECHECK-NEXT:   ^bb0(
// CANONICALIZECHECK-SAME:       %[[ARG4:[a-zA-Z0-9_]+]]: f32
// CANONICALIZECHECK-SAME:       %[[ARG5:[a-zA-Z0-9_]+]]: f32
// CANONICALIZECHECK-NEXT:     %[[S2:.+]] = arith.mulf %[[ARG4]], %[[ARG5]]
// CANONICALIZECHECK-NEXT:     linalg.yield %[[S2]]
//      CANONICALIZECHECK:   return %[[GENERIC1]], %[[GENERIC2]]

// -----

// The peeled statement is expected to produce at least one result. Here the
// first statement (`bufferization.dealloc_tensor`) has no results, so the
// operation is not decomposed.
#map0 = affine_map<(d0) -> (d0)>
func.func @first_statement_no_result(%arg0 : tensor<27xi32>) -> tensor<27xi32> {
  %init = tensor.empty() : tensor<27xi32>
  %r = linalg.generic {
    indexing_maps = [#map0, #map0],
    iterator_types = ["parallel"]}
    ins(%arg0 : tensor<27xi32>)
    outs(%init : tensor<27xi32>) {
    ^bb0(%b0 : i32, %b1 : i32):
      bufferization.dealloc_tensor %init : tensor<27xi32>
      %0 = arith.addi %b0, %b1 : i32
      linalg.yield %0 : i32
  } -> tensor<27xi32>
  return %r : tensor<27xi32>
}
//  CHECK-DAG: #[[MAP0:.+]] = affine_map<(d0) -> (d0)>
//      CHECK: func.func @first_statement_no_result(
//      CHECK:   %[[GENERIC:.+]] = linalg.generic
//      CHECK:   bufferization.dealloc_tensor
//      CHECK:   arith.addi
//      CHECK:   linalg.yield
//      CHECK:   return %[[GENERIC]]

// CANONICALIZECHECK-DAG: #[[MAP0:.+]] = affine_map<(d0) -> (d0)>
//      CANONICALIZECHECK: func.func @first_statement_no_result(
//      CANONICALIZECHECK:   %[[GENERIC:.+]] = linalg.generic
//      CANONICALIZECHECK:   bufferization.dealloc_tensor
//      CANONICALIZECHECK:   arith.addi
//      CANONICALIZECHECK:   linalg.yield
//      CANONICALIZECHECK:   return %[[GENERIC]]

// -----

// The residual op gets the results of the peeled op as extra inputs, placed
// before the original outputs, so uses of an original output block argument
// must be remapped past those extra inputs.
#map0 = affine_map<(d0) -> (d0)>
func.func @use_output_block_arg(%arg0 : tensor<4xf32>, %arg1 : tensor<4xf32>)
    -> tensor<4xf32> {
  %r = linalg.generic {
    indexing_maps = [#map0, #map0],
    iterator_types = ["parallel"]}
    ins(%arg0 : tensor<4xf32>)
    outs(%arg1 : tensor<4xf32>) {
    ^bb0(%b0 : f32, %b1 : f32):
      %0 = arith.mulf %b0, %b0 : f32
      %1 = arith.addf %0, %b1 : f32
      linalg.yield %1 : f32
  } -> tensor<4xf32>
  return %r : tensor<4xf32>
}
//      CHECK: func.func @use_output_block_arg(
//      CHECK:   %[[GENERIC0:.+]]:2 = linalg.generic
//      CHECK:     arith.mulf
//      CHECK:   %[[GENERIC1:.+]] = linalg.generic
// CHECK-SAME:       ins(%{{.+}}, %[[GENERIC0]]#1 :
// CHECK-NEXT:   ^bb0(
// CHECK-SAME:       %[[B0:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[B1:[a-zA-Z0-9_]+]]: f32
// CHECK-SAME:       %[[B2:[a-zA-Z0-9_]+]]: f32
// CHECK-NEXT:     %[[S:.+]] = arith.addf %[[B1]], %[[B2]] : f32
// CHECK-NEXT:     linalg.yield %[[S]]
//      CHECK:   return %[[GENERIC1]]

//      CANONICALIZECHECK: func.func @use_output_block_arg(
//      CANONICALIZECHECK:   %[[GENERIC0:.+]] = linalg.generic
//      CANONICALIZECHECK:     arith.mulf
//      CANONICALIZECHECK:   %[[GENERIC1:.+]] = linalg.generic
// CANONICALIZECHECK-SAME:       ins(%[[GENERIC0]] :
// CANONICALIZECHECK-NEXT:   ^bb0(
// CANONICALIZECHECK-SAME:       %[[B0:[a-zA-Z0-9_]+]]: f32
// CANONICALIZECHECK-SAME:       %[[B1:[a-zA-Z0-9_]+]]: f32
// CANONICALIZECHECK-NEXT:     %[[S:.+]] = arith.addf %[[B0]], %[[B1]] : f32
// CANONICALIZECHECK-NEXT:     linalg.yield %[[S]]
//      CANONICALIZECHECK:   return %[[GENERIC1]]

// -----

// Uses of the block arguments that are nested in the region of an op in the
// body must be remapped too, in both the peeled and the residual op.
#map_nested = affine_map<(d0) -> (d0)>
func.func @nested_region_use_of_block_arg(%arg0 : tensor<4xf32>)
    -> tensor<4xf32> {
  %r = linalg.generic {
    indexing_maps = [#map_nested],
    iterator_types = ["parallel"]}
    outs(%arg0 : tensor<4xf32>) {
    ^bb0(%b0 : f32):
      %0 = scf.execute_region -> f32 no_inline {
        %2 = arith.mulf %b0, %b0 : f32
        scf.yield %2 : f32
      }
      %1 = scf.execute_region -> f32 no_inline {
        %3 = arith.subf %0, %b0 : f32
        scf.yield %3 : f32
      }
      linalg.yield %1 : f32
  } -> tensor<4xf32>
  return %r : tensor<4xf32>
}
//      CHECK: func.func @nested_region_use_of_block_arg(
//      CHECK:   %[[GENERIC0:.+]]:2 = linalg.generic
//      CHECK:   ^bb0(%[[P0:[a-zA-Z0-9_]+]]: f32, %{{.+}}: f32):
//      CHECK:     scf.execute_region
// CHECK-NEXT:       arith.mulf %[[P0]], %[[P0]] : f32
//      CHECK:   %[[GENERIC1:.+]] = linalg.generic
// CHECK-SAME:       ins(%[[GENERIC0]]#1 :
// CHECK-NEXT:   ^bb0(%[[R0:[a-zA-Z0-9_]+]]: f32, %[[R1:[a-zA-Z0-9_]+]]: f32):
//      CHECK:     scf.execute_region
// CHECK-NEXT:       arith.subf %[[R0]], %[[R1]] : f32
//      CHECK:   return %[[GENERIC1]]

//      CANONICALIZECHECK: func.func @nested_region_use_of_block_arg(
//      CANONICALIZECHECK:   %[[GENERIC0:.+]]:2 = linalg.generic
//      CANONICALIZECHECK:   ^bb0(%[[P0:[a-zA-Z0-9_]+]]: f32, %{{.+}}: f32):
//      CANONICALIZECHECK:     scf.execute_region
// CANONICALIZECHECK-NEXT:       arith.mulf %[[P0]], %[[P0]] : f32
//      CANONICALIZECHECK:   %[[GENERIC1:.+]] = linalg.generic
// CANONICALIZECHECK-SAME:       ins(%[[GENERIC0]]#1 :
// CANONICALIZECHECK-NEXT:   ^bb0(%[[R0:[a-zA-Z0-9_]+]]: f32, %[[R1:[a-zA-Z0-9_]+]]: f32):
//      CANONICALIZECHECK:     scf.execute_region
// CANONICALIZECHECK-NEXT:       arith.subf %[[R0]], %[[R1]] : f32
//      CANONICALIZECHECK:   return %[[GENERIC1]]
