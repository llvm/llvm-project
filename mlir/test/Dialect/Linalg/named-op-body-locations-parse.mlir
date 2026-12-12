// Bodies rebuilt by the parser take the op's location, also from a location
// alias defined later.

// RUN: mlir-opt %s --mlir-print-debuginfo --mlir-print-op-generic \
// RUN:   --mlir-print-local-scope | FileCheck %s
// RUN: mlir-opt %s --mlir-print-debuginfo | mlir-opt --mlir-print-debuginfo \
// RUN:   --mlir-print-op-generic --mlir-print-local-scope | FileCheck %s

// CHECK-LABEL: sym_name = "matmul"
// CHECK: "linalg.matmul"
// CHECK-NEXT: ^bb0(%{{.*}}: f32 loc("model.py":12:9), %{{.*}}: f32 loc("model.py":12:9), %{{.*}}: f32 loc("model.py":12:9)):
// CHECK-NEXT: "arith.mulf"{{.*}} loc("model.py":12:9)
// CHECK-NEXT: "arith.addf"{{.*}} loc("model.py":12:9)
// CHECK-NEXT: "linalg.yield"{{.*}} loc("model.py":12:9)
func.func @matmul(%a: tensor<4x8xf32>, %b: tensor<8x4xf32>, %c: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %0 = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x4xf32>)
                     outs(%c : tensor<4x4xf32>) -> tensor<4x4xf32> loc("model.py":12:9)
  return %0 : tensor<4x4xf32>
}

// CHECK-LABEL: sym_name = "fill_alias"
// CHECK: "linalg.fill"
// CHECK-NEXT: ^bb0(%{{.*}}: f32 loc("fill.py":3:1), %{{.*}}: f32 loc("fill.py":3:1)):
// CHECK-NEXT: "linalg.yield"{{.*}} loc("fill.py":3:1)
func.func @fill_alias(%f: f32, %c: memref<4xf32>) {
  linalg.fill ins(%f : f32) outs(%c : memref<4xf32>) loc(#fill_loc)
  return
}

// CHECK-LABEL: sym_name = "map_short"
// CHECK: "linalg.map"
// CHECK-NEXT: ^bb0(%{{.*}}: f32 loc("map.py":5:2), %{{.*}}: f32 loc("map.py":5:2), %{{.*}}: f32 loc("map.py":5:2)):
// CHECK-NEXT: "arith.addf"{{.*}} loc("map.py":5:2)
// CHECK-NEXT: "linalg.yield"{{.*}} loc("map.py":5:2)
func.func @map_short(%a: memref<4xf32>, %b: memref<4xf32>, %c: memref<4xf32>) {
  linalg.map { arith.addf } ins(%a, %b : memref<4xf32>, memref<4xf32>) outs(%c : memref<4xf32>) loc("map.py":5:2)
  return
}

// CHECK-LABEL: sym_name = "transpose"
// CHECK: "linalg.transpose"
// CHECK: "linalg.yield"{{.*}} loc("transpose.py":2:4)
func.func @transpose(%a: memref<4x8xf32>, %c: memref<8x4xf32>) {
  linalg.transpose ins(%a : memref<4x8xf32>) outs(%c : memref<8x4xf32>) permutation = [1, 0] loc("transpose.py":2:4)
  return
}

// Without a trailing location, the body takes the op's position in this file.
// CHECK-LABEL: sym_name = "no_loc"
// CHECK: "linalg.fill"
// CHECK-NEXT: ^bb0(%{{.*}}: f32 loc("{{.*}}named-op-body-locations-parse.mlir":[[@LINE+4]]:3), %{{.*}}: f32 loc("{{.*}}named-op-body-locations-parse.mlir":[[@LINE+4]]:3)):
// CHECK-NEXT: "linalg.yield"{{.*}} loc("{{.*}}named-op-body-locations-parse.mlir":[[@LINE+3]]:3)
// CHECK-NEXT: }) : (f32, memref<4xf32>) -> () loc("{{.*}}named-op-body-locations-parse.mlir":[[@LINE+2]]:3)
func.func @no_loc(%f: f32, %c: memref<4xf32>) {
  linalg.fill ins(%f : f32) outs(%c : memref<4xf32>)
  return
}

#fill_loc = loc("fill.py":3:1)
