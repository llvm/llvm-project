// Named-op bodies built by passes take the op's location.

// RUN: mlir-opt %s --linalg-specialize-generic-ops --mlir-print-debuginfo \
// RUN:   --mlir-print-op-generic --mlir-print-local-scope \
// RUN:   | FileCheck %s --check-prefix=SPEC
// RUN: mlir-opt %s --linalg-specialize-generic-ops --linalg-generalize-named-ops \
// RUN:   --convert-linalg-to-loops --mlir-print-debuginfo --mlir-print-local-scope \
// RUN:   | FileCheck %s --check-prefix=LOOPS

#map_a = affine_map<(d0, d1, d2) -> (d0, d2)>
#map_b = affine_map<(d0, d1, d2) -> (d2, d1)>
#map_c = affine_map<(d0, d1, d2) -> (d0, d1)>

// SPEC-LABEL: sym_name = "mm"
// SPEC: "linalg.matmul"
// SPEC-NEXT: ^bb0(%{{.*}}: f32 loc("matmul.py":3:5), %{{.*}}: f32 loc("matmul.py":3:5), %{{.*}}: f32 loc("matmul.py":3:5)):
// SPEC-NEXT: "arith.mulf"{{.*}} loc("matmul.py":3:5)
// SPEC-NEXT: "arith.addf"{{.*}} loc("matmul.py":3:5)
// SPEC-NEXT: "linalg.yield"{{.*}} loc("matmul.py":3:5)
// SPEC-NEXT: }) : {{.*}} loc("matmul.py":3:5)

// LOOPS-LABEL: func.func @mm
// LOOPS: arith.mulf {{.*}} loc("matmul.py":3:5)
// LOOPS: arith.addf {{.*}} loc("matmul.py":3:5)
func.func @mm(%a: memref<4x8xf32>, %b: memref<8x4xf32>, %c: memref<4x4xf32>) {
  linalg.generic {indexing_maps = [#map_a, #map_b, #map_c],
                  iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%a, %b : memref<4x8xf32>, memref<8x4xf32>) outs(%c : memref<4x4xf32>) {
  ^bb0(%x: f32, %y: f32, %acc: f32):
    %m = arith.mulf %x, %y : f32
    %s = arith.addf %acc, %m : f32
    linalg.yield %s : f32
  } loc("matmul.py":3:5)
  return
}

// SPEC-LABEL: sym_name = "fill"
// SPEC: "linalg.fill"
// SPEC-NEXT: ^bb0(%{{.*}}: f32 loc("fill.py":7:1), %{{.*}}: f32 loc("fill.py":7:1)):
// SPEC-NEXT: "linalg.yield"{{.*}} loc("fill.py":7:1)

// LOOPS-LABEL: func.func @fill
// LOOPS: memref.store {{.*}} loc("fill.py":7:1)
func.func @fill(%f: f32, %c: memref<4x4xf32>) {
  linalg.generic {indexing_maps = [affine_map<(d0, d1) -> ()>, affine_map<(d0, d1) -> (d0, d1)>],
                  iterator_types = ["parallel", "parallel"]}
      ins(%f : f32) outs(%c : memref<4x4xf32>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  } loc("fill.py":7:1)
  return
}
