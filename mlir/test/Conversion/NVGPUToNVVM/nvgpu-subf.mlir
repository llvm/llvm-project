// RUN: mlir-opt %s -split-input-file -convert-nvgpu-to-nvvm | FileCheck %s
// RUN: mlir-opt %s -split-input-file -convert-nvgpu-to-nvvm -convert-vector-to-llvm | FileCheck %s --check-prefix=CHECK-E2E

// CHECK-LABEL: @subf_scalar
// CHECK-SAME: %[[A:[^:]+]]: f16, %[[B:[^:]+]]: f16, %[[C:[^:]+]]: bf16, %[[D:[^:]+]]: bf16, %[[E:[^:]+]]: f32, %[[F:[^:]+]]: f32, %[[G:[^:]+]]: f64, %[[H:[^:]+]]: f64
func.func @subf_scalar(%a : f16, %b : f16, %c : bf16, %d : bf16, %e : f32,
                       %f : f32, %g : f64, %h : f64) -> (f16, bf16, f32, f64) {
  // CHECK-NOT: vector.
  // CHECK: %[[R0:.+]] = nvvm.subf %[[A]], %[[B]] : f16
  // CHECK: %[[R1:.+]] = nvvm.subf %[[C]], %[[D]] : bf16
  // CHECK: %[[R2:.+]] = nvvm.subf %[[E]], %[[F]] rnd = <rp> : f32
  // CHECK: %[[R3:.+]] = nvvm.subf %[[G]], %[[H]] : f64
  // CHECK-NOT: vector.
  // CHECK: return %[[R0]], %[[R1]], %[[R2]], %[[R3]]
  %0 = nvgpu.subf %a, %b : f16
  %1 = nvgpu.subf %c, %d : bf16
  %2 = nvgpu.subf %e, %f <{rnd = #nvvm.fp_rnd_mode<rp>}> : f32
  %3 = nvgpu.subf %g, %h : f64
  return %0, %1, %2, %3 : f16, bf16, f32, f64
}

// -----

// CHECK-LABEL: @subf_packed_x2
// CHECK-SAME: %[[A:[^:]+]]: vector<2xf16>, %[[B:[^:]+]]: vector<2xf16>, %[[C:[^:]+]]: vector<2xbf16>, %[[D:[^:]+]]: vector<2xbf16>, %[[E:[^:]+]]: vector<2xf32>, %[[F:[^:]+]]: vector<2xf32>
func.func @subf_packed_x2(%a : vector<2xf16>, %b : vector<2xf16>,
                          %c : vector<2xbf16>, %d : vector<2xbf16>,
                          %e : vector<2xf32>, %f : vector<2xf32>)
    -> (vector<2xf16>, vector<2xbf16>, vector<2xf32>) {
  // CHECK-NOT: vector.
  // CHECK: %[[R0:.+]] = nvvm.subf %[[A]], %[[B]] : vector<2xf16>
  // CHECK: %[[R1:.+]] = nvvm.subf %[[C]], %[[D]] : vector<2xbf16>
  // CHECK: %[[R2:.+]] = nvvm.subf %[[E]], %[[F]] : vector<2xf32>
  // CHECK-NOT: vector.
  // CHECK: return %[[R0]], %[[R1]], %[[R2]]
  %0 = nvgpu.subf %a, %b : vector<2xf16>
  %1 = nvgpu.subf %c, %d : vector<2xbf16>
  %2 = nvgpu.subf %e, %f : vector<2xf32>
  return %0, %1, %2 : vector<2xf16>, vector<2xbf16>, vector<2xf32>
}

// -----

// CHECK-LABEL: @subf_v5f16_scalar_tail
// CHECK-SAME: %[[A:[^:]+]]: vector<5xf16>, %[[B:[^:]+]]: vector<5xf16>
func.func @subf_v5f16_scalar_tail(%a : vector<5xf16>, %b : vector<5xf16>) -> vector<5xf16> {
  // CHECK: %[[A0:.+]] = vector.extract_strided_slice %[[A]] offsets = [0], sizes = [2], strides = [1]
  // CHECK: %[[B0:.+]] = vector.extract_strided_slice %[[B]] offsets = [0], sizes = [2], strides = [1]
  // CHECK: nvvm.subf %[[A0]], %[[B0]] rnd = <rn> sat = <sat> ftz = true : vector<2xf16>
  // CHECK: %[[A1:.+]] = vector.extract_strided_slice %[[A]] offsets = [2], sizes = [2], strides = [1]
  // CHECK: %[[B1:.+]] = vector.extract_strided_slice %[[B]] offsets = [2], sizes = [2], strides = [1]
  // CHECK: nvvm.subf %[[A1]], %[[B1]] rnd = <rn> sat = <sat> ftz = true : vector<2xf16>
  // CHECK: %[[A2:.+]] = vector.extract %[[A]][4] : f16 from vector<5xf16>
  // CHECK: %[[B2:.+]] = vector.extract %[[B]][4] : f16 from vector<5xf16>
  // CHECK: nvvm.subf %[[A2]], %[[B2]] rnd = <rn> sat = <sat> ftz = true : f16
  // CHECK: %[[R:.+]] = vector.insert {{.*}} [4] : f16 into vector<5xf16>
  // CHECK-NOT: nvvm.subf
  // CHECK: return %[[R]]
  %0 = nvgpu.subf %a, %b <{rnd = #nvvm.fp_rnd_mode<rn>, sat = #nvvm.sat_mode<sat>, ftz = true}> : vector<5xf16>
  return %0 : vector<5xf16>
}

// -----

// CHECK-LABEL: @subf_v2x2f64_scalarized
// CHECK-SAME: %[[A:[^:]+]]: vector<2x2xf64>, %[[B:[^:]+]]: vector<2x2xf64>
func.func @subf_v2x2f64_scalarized(%a : vector<2x2xf64>, %b : vector<2x2xf64>)
    -> vector<2x2xf64> {
  // CHECK: %[[FA:.+]] = vector.shape_cast %[[A]] : vector<2x2xf64> to vector<4xf64>
  // CHECK: %[[FB:.+]] = vector.shape_cast %[[B]] : vector<2x2xf64> to vector<4xf64>
  // CHECK: %[[A0:.+]] = vector.extract %[[FA]][0] : f64 from vector<4xf64>
  // CHECK: %[[B0:.+]] = vector.extract %[[FB]][0] : f64 from vector<4xf64>
  // CHECK: nvvm.subf %[[A0]], %[[B0]] : f64
  // CHECK: %[[A1:.+]] = vector.extract %[[FA]][1] : f64 from vector<4xf64>
  // CHECK: %[[B1:.+]] = vector.extract %[[FB]][1] : f64 from vector<4xf64>
  // CHECK: nvvm.subf %[[A1]], %[[B1]] : f64
  // CHECK: %[[A2:.+]] = vector.extract %[[FA]][2] : f64 from vector<4xf64>
  // CHECK: %[[B2:.+]] = vector.extract %[[FB]][2] : f64 from vector<4xf64>
  // CHECK: nvvm.subf %[[A2]], %[[B2]] : f64
  // CHECK: %[[A3:.+]] = vector.extract %[[FA]][3] : f64 from vector<4xf64>
  // CHECK: %[[B3:.+]] = vector.extract %[[FB]][3] : f64 from vector<4xf64>
  // CHECK: nvvm.subf %[[A3]], %[[B3]] : f64
  // CHECK: %[[ACC:.+]] = vector.insert {{.*}} [3] : f64 into vector<4xf64>
  // CHECK-NOT: nvvm.subf
  // CHECK: %[[R:.+]] = vector.shape_cast %[[ACC]] : vector<4xf64> to vector<2x2xf64>
  // CHECK: return %[[R]]
  %0 = nvgpu.subf %a, %b : vector<2x2xf64>
  return %0 : vector<2x2xf64>
}

// -----

// CHECK-E2E-LABEL: @e2e_subf_v3f32
// CHECK-E2E-NOT: vector.
// CHECK-E2E: llvm.shufflevector
// CHECK-E2E: nvvm.subf {{.*}} : vector<2xf32>
// CHECK-E2E: llvm.extractelement
// CHECK-E2E: nvvm.subf {{.*}} : f32
// CHECK-E2E: llvm.insertelement
// CHECK-E2E-NOT: vector.
// CHECK-E2E: return
func.func @e2e_subf_v3f32(%a : vector<3xf32>, %b : vector<3xf32>)
    -> vector<3xf32> {
  %0 = nvgpu.subf %a, %b : vector<3xf32>
  return %0 : vector<3xf32>
}
