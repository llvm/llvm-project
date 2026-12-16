// RUN: mlir-opt %s -split-input-file -convert-nvgpu-to-nvvm | FileCheck %s
// RUN: mlir-opt %s -split-input-file -convert-nvgpu-to-nvvm -convert-vector-to-llvm | FileCheck %s --check-prefix=CHECK-E2E

// CHECK-LABEL: @addf_scalar
// CHECK-SAME: %[[F16:[^:]+]]: f16, %[[BF16:[^:]+]]: bf16, %[[F32:[^:]+]]: f32, %[[F64:[^:]+]]: f64
func.func @addf_scalar(%f16 : f16, %bf16 : bf16, %f32 : f32, %f64 : f64)
    -> (f16, bf16, f32, f64) {
  // CHECK-NOT: vector.
  // CHECK: %[[R0:.+]] = nvvm.addf %[[F16]], %[[F16]] : f16
  // CHECK: %[[R1:.+]] = nvvm.addf %[[BF16]], %[[BF16]] : bf16
  // CHECK: %[[R2:.+]] = nvvm.addf %[[F32]], %[[F32]] : f32
  // CHECK: %[[R3:.+]] = nvvm.addf %[[F64]], %[[F64]] : f64
  // CHECK-NOT: vector.
  // CHECK: return %[[R0]], %[[R1]], %[[R2]], %[[R3]]
  %0 = nvgpu.addf %f16, %f16 : f16
  %1 = nvgpu.addf %bf16, %bf16 : bf16
  %2 = nvgpu.addf %f32, %f32 : f32
  %3 = nvgpu.addf %f64, %f64 : f64
  return %0, %1, %2, %3 : f16, bf16, f32, f64
}

// -----

// CHECK-LABEL: @addf_packed_x2
// CHECK-SAME: %[[F16:[^:]+]]: vector<2xf16>, %[[BF16:[^:]+]]: vector<2xbf16>, %[[F32:[^:]+]]: vector<2xf32>
func.func @addf_packed_x2(%f16 : vector<2xf16>, %bf16 : vector<2xbf16>,
                          %f32 : vector<2xf32>)
    -> (vector<2xf16>, vector<2xbf16>, vector<2xf32>) {
  // CHECK-NOT: vector.
  // CHECK: %[[R0:.+]] = nvvm.addf %[[F16]], %[[F16]] : vector<2xf16>
  // CHECK: %[[R1:.+]] = nvvm.addf %[[BF16]], %[[BF16]] : vector<2xbf16>
  // CHECK: %[[R2:.+]] = nvvm.addf %[[F32]], %[[F32]] : vector<2xf32>
  // CHECK-NOT: vector.
  // CHECK: return %[[R0]], %[[R1]], %[[R2]]
  %0 = nvgpu.addf %f16, %f16 : vector<2xf16>
  %1 = nvgpu.addf %bf16, %bf16 : vector<2xbf16>
  %2 = nvgpu.addf %f32, %f32 : vector<2xf32>
  return %0, %1, %2 : vector<2xf16>, vector<2xbf16>, vector<2xf32>
}

// -----

// CHECK-LABEL: @addf_v8f16
// CHECK-SAME: %[[A:[^:]+]]: vector<8xf16>, %[[B:[^:]+]]: vector<8xf16>
func.func @addf_v8f16(%a : vector<8xf16>, %b : vector<8xf16>) -> vector<8xf16> {
  // CHECK: %[[INIT:.+]] = arith.constant dense<0.000000e+00> : vector<8xf16>
  // CHECK: %[[A0:.+]] = vector.extract_strided_slice %[[A]] offsets = [0], sizes = [2], strides = [1] : vector<8xf16> to vector<2xf16>
  // CHECK: %[[B0:.+]] = vector.extract_strided_slice %[[B]] offsets = [0], sizes = [2], strides = [1] : vector<8xf16> to vector<2xf16>
  // CHECK: %[[R0:.+]] = nvvm.addf %[[A0]], %[[B0]] : vector<2xf16>
  // CHECK: %[[ACC0:.+]] = vector.insert_strided_slice %[[R0]], %[[INIT]] offsets = [0], strides = [1] : vector<2xf16> into vector<8xf16>
  // CHECK: %[[A1:.+]] = vector.extract_strided_slice %[[A]] offsets = [2], sizes = [2], strides = [1] : vector<8xf16> to vector<2xf16>
  // CHECK: %[[B1:.+]] = vector.extract_strided_slice %[[B]] offsets = [2], sizes = [2], strides = [1] : vector<8xf16> to vector<2xf16>
  // CHECK: %[[R1:.+]] = nvvm.addf %[[A1]], %[[B1]] : vector<2xf16>
  // CHECK: %[[ACC1:.+]] = vector.insert_strided_slice %[[R1]], %[[ACC0]] offsets = [2], strides = [1] : vector<2xf16> into vector<8xf16>
  // CHECK: vector.extract_strided_slice %[[A]] offsets = [4], sizes = [2], strides = [1]
  // CHECK: vector.extract_strided_slice %[[B]] offsets = [4], sizes = [2], strides = [1]
  // CHECK: nvvm.addf {{.*}} : vector<2xf16>
  // CHECK: vector.insert_strided_slice {{.*}} offsets = [4], strides = [1] : vector<2xf16> into vector<8xf16>
  // CHECK: vector.extract_strided_slice %[[A]] offsets = [6], sizes = [2], strides = [1]
  // CHECK: vector.extract_strided_slice %[[B]] offsets = [6], sizes = [2], strides = [1]
  // CHECK: nvvm.addf {{.*}} : vector<2xf16>
  // CHECK: %[[ACC3:.+]] = vector.insert_strided_slice {{.*}} offsets = [6], strides = [1] : vector<2xf16> into vector<8xf16>
  // CHECK-NOT: nvvm.addf
  // CHECK: return %[[ACC3]]
  %0 = nvgpu.addf %a, %b : vector<8xf16>
  return %0 : vector<8xf16>
}

// -----

// CHECK-LABEL: @addf_v3f32_scalar_tail
// CHECK-SAME: %[[A:[^:]+]]: vector<3xf32>, %[[B:[^:]+]]: vector<3xf32>
func.func @addf_v3f32_scalar_tail(%a : vector<3xf32>, %b : vector<3xf32>) -> vector<3xf32> {
  // CHECK: %[[INIT:.+]] = arith.constant dense<0.000000e+00> : vector<3xf32>
  // CHECK: %[[A0:.+]] = vector.extract_strided_slice %[[A]] offsets = [0], sizes = [2], strides = [1] : vector<3xf32> to vector<2xf32>
  // CHECK: %[[B0:.+]] = vector.extract_strided_slice %[[B]] offsets = [0], sizes = [2], strides = [1] : vector<3xf32> to vector<2xf32>
  // CHECK: %[[R0:.+]] = nvvm.addf %[[A0]], %[[B0]] : vector<2xf32>
  // CHECK: %[[ACC0:.+]] = vector.insert_strided_slice %[[R0]], %[[INIT]] offsets = [0], strides = [1] : vector<2xf32> into vector<3xf32>
  // CHECK: %[[A1:.+]] = vector.extract %[[A]][2] : f32 from vector<3xf32>
  // CHECK: %[[B1:.+]] = vector.extract %[[B]][2] : f32 from vector<3xf32>
  // CHECK: %[[R1:.+]] = nvvm.addf %[[A1]], %[[B1]] : f32
  // CHECK: %[[ACC1:.+]] = vector.insert %[[R1]], %[[ACC0]] [2] : f32 into vector<3xf32>
  // CHECK: return %[[ACC1]]
  %0 = nvgpu.addf %a, %b : vector<3xf32>
  return %0 : vector<3xf32>
}

// -----

// CHECK-LABEL: @addf_v1f16
// CHECK-SAME: %[[A:[^:]+]]: vector<1xf16>, %[[B:[^:]+]]: vector<1xf16>
func.func @addf_v1f16(%a : vector<1xf16>, %b : vector<1xf16>) -> vector<1xf16> {
  // CHECK: %[[INIT:.+]] = arith.constant dense<0.000000e+00> : vector<1xf16>
  // CHECK: %[[A0:.+]] = vector.extract %[[A]][0] : f16 from vector<1xf16>
  // CHECK: %[[B0:.+]] = vector.extract %[[B]][0] : f16 from vector<1xf16>
  // CHECK: %[[R0:.+]] = nvvm.addf %[[A0]], %[[B0]] : f16
  // CHECK: %[[ACC0:.+]] = vector.insert %[[R0]], %[[INIT]] [0] : f16 into vector<1xf16>
  // CHECK: return %[[ACC0]]
  %0 = nvgpu.addf %a, %b : vector<1xf16>
  return %0 : vector<1xf16>
}

// -----

// CHECK-LABEL: @addf_v2f64_scalarized
// CHECK-SAME: %[[A:[^:]+]]: vector<2xf64>, %[[B:[^:]+]]: vector<2xf64>
func.func @addf_v2f64_scalarized(%a : vector<2xf64>, %b : vector<2xf64>) -> vector<2xf64> {
  // CHECK: %[[INIT:.+]] = arith.constant dense<0.000000e+00> : vector<2xf64>
  // CHECK: %[[A0:.+]] = vector.extract %[[A]][0] : f64 from vector<2xf64>
  // CHECK: %[[B0:.+]] = vector.extract %[[B]][0] : f64 from vector<2xf64>
  // CHECK: %[[R0:.+]] = nvvm.addf %[[A0]], %[[B0]] : f64
  // CHECK: %[[ACC0:.+]] = vector.insert %[[R0]], %[[INIT]] [0] : f64 into vector<2xf64>
  // CHECK: %[[A1:.+]] = vector.extract %[[A]][1] : f64 from vector<2xf64>
  // CHECK: %[[B1:.+]] = vector.extract %[[B]][1] : f64 from vector<2xf64>
  // CHECK: %[[R1:.+]] = nvvm.addf %[[A1]], %[[B1]] : f64
  // CHECK: %[[ACC1:.+]] = vector.insert %[[R1]], %[[ACC0]] [1] : f64 into vector<2xf64>
  // CHECK: return %[[ACC1]]
  %0 = nvgpu.addf %a, %b : vector<2xf64>
  return %0 : vector<2xf64>
}

// -----

// CHECK-LABEL: @addf_v2x3bf16
// CHECK-SAME: %[[A:[^:]+]]: vector<2x3xbf16>, %[[B:[^:]+]]: vector<2x3xbf16>
func.func @addf_v2x3bf16(%a : vector<2x3xbf16>, %b : vector<2x3xbf16>)
    -> vector<2x3xbf16> {
  // CHECK: %[[FA:.+]] = vector.shape_cast %[[A]] : vector<2x3xbf16> to vector<6xbf16>
  // CHECK: %[[FB:.+]] = vector.shape_cast %[[B]] : vector<2x3xbf16> to vector<6xbf16>
  // CHECK: vector.extract_strided_slice %[[FA]] offsets = [0], sizes = [2], strides = [1]
  // CHECK: vector.extract_strided_slice %[[FB]] offsets = [0], sizes = [2], strides = [1]
  // CHECK: nvvm.addf {{.*}} : vector<2xbf16>
  // CHECK: vector.extract_strided_slice %[[FA]] offsets = [2], sizes = [2], strides = [1]
  // CHECK: vector.extract_strided_slice %[[FB]] offsets = [2], sizes = [2], strides = [1]
  // CHECK: nvvm.addf {{.*}} : vector<2xbf16>
  // CHECK: vector.extract_strided_slice %[[FA]] offsets = [4], sizes = [2], strides = [1]
  // CHECK: vector.extract_strided_slice %[[FB]] offsets = [4], sizes = [2], strides = [1]
  // CHECK: nvvm.addf {{.*}} : vector<2xbf16>
  // CHECK: %[[ACC:.+]] = vector.insert_strided_slice {{.*}} offsets = [4], strides = [1] : vector<2xbf16> into vector<6xbf16>
  // CHECK-NOT: nvvm.addf
  // CHECK: %[[R:.+]] = vector.shape_cast %[[ACC]] : vector<6xbf16> to vector<2x3xbf16>
  // CHECK: return %[[R]]
  %0 = nvgpu.addf %a, %b : vector<2x3xbf16>
  return %0 : vector<2x3xbf16>
}

// -----

// CHECK-LABEL: @addf_v1x2f32_single_chunk
// CHECK-SAME: %[[A:[^:]+]]: vector<1x2xf32>, %[[B:[^:]+]]: vector<1x2xf32>
func.func @addf_v1x2f32_single_chunk(%a : vector<1x2xf32>, %b : vector<1x2xf32>)
    -> vector<1x2xf32> {
  // CHECK-NOT: arith.constant
  // CHECK: %[[FA:.+]] = vector.shape_cast %[[A]] : vector<1x2xf32> to vector<2xf32>
  // CHECK: %[[FB:.+]] = vector.shape_cast %[[B]] : vector<1x2xf32> to vector<2xf32>
  // CHECK-NEXT: %[[R:.+]] = nvvm.addf %[[FA]], %[[FB]] : vector<2xf32>
  // CHECK-NEXT: %[[RS:.+]] = vector.shape_cast %[[R]] : vector<2xf32> to vector<1x2xf32>
  // CHECK-NEXT: return %[[RS]]
  %0 = nvgpu.addf %a, %b : vector<1x2xf32>
  return %0 : vector<1x2xf32>
}

// -----

// CHECK-LABEL: @addf_v2x1f16_single_chunk
// CHECK-SAME: %[[A:[^:]+]]: vector<2x1xf16>, %[[B:[^:]+]]: vector<2x1xf16>
func.func @addf_v2x1f16_single_chunk(%a : vector<2x1xf16>, %b : vector<2x1xf16>)
    -> vector<2x1xf16> {
  // CHECK-NOT: arith.constant
  // CHECK: %[[FA:.+]] = vector.shape_cast %[[A]] : vector<2x1xf16> to vector<2xf16>
  // CHECK: %[[FB:.+]] = vector.shape_cast %[[B]] : vector<2x1xf16> to vector<2xf16>
  // CHECK-NEXT: %[[R:.+]] = nvvm.addf %[[FA]], %[[FB]] : vector<2xf16>
  // CHECK-NEXT: %[[RS:.+]] = vector.shape_cast %[[R]] : vector<2xf16> to vector<2x1xf16>
  // CHECK-NEXT: return %[[RS]]
  %0 = nvgpu.addf %a, %b : vector<2x1xf16>
  return %0 : vector<2x1xf16>
}

// -----

// CHECK-LABEL: @addf_v3x1f32_scalar_tail
// CHECK-SAME: %[[A:[^:]+]]: vector<3x1xf32>, %[[B:[^:]+]]: vector<3x1xf32>
func.func @addf_v3x1f32_scalar_tail(%a : vector<3x1xf32>, %b : vector<3x1xf32>)
    -> vector<3x1xf32> {
  // CHECK: %[[FA:.+]] = vector.shape_cast %[[A]] : vector<3x1xf32> to vector<3xf32>
  // CHECK: %[[FB:.+]] = vector.shape_cast %[[B]] : vector<3x1xf32> to vector<3xf32>
  // CHECK: %[[INIT:.+]] = arith.constant dense<0.000000e+00> : vector<3xf32>
  // CHECK: %[[A0:.+]] = vector.extract_strided_slice %[[FA]] offsets = [0], sizes = [2], strides = [1] : vector<3xf32> to vector<2xf32>
  // CHECK: %[[B0:.+]] = vector.extract_strided_slice %[[FB]] offsets = [0], sizes = [2], strides = [1] : vector<3xf32> to vector<2xf32>
  // CHECK: %[[R0:.+]] = nvvm.addf %[[A0]], %[[B0]] : vector<2xf32>
  // CHECK: %[[ACC0:.+]] = vector.insert_strided_slice %[[R0]], %[[INIT]] offsets = [0], strides = [1] : vector<2xf32> into vector<3xf32>
  // CHECK: %[[A1:.+]] = vector.extract %[[FA]][2] : f32 from vector<3xf32>
  // CHECK: %[[B1:.+]] = vector.extract %[[FB]][2] : f32 from vector<3xf32>
  // CHECK: %[[R1:.+]] = nvvm.addf %[[A1]], %[[B1]] : f32
  // CHECK: %[[ACC1:.+]] = vector.insert %[[R1]], %[[ACC0]] [2] : f32 into vector<3xf32>
  // CHECK: %[[R:.+]] = vector.shape_cast %[[ACC1]] : vector<3xf32> to vector<3x1xf32>
  // CHECK: return %[[R]]
  %0 = nvgpu.addf %a, %b : vector<3x1xf32>
  return %0 : vector<3x1xf32>
}

// -----

// CHECK-LABEL: @addf_modes
func.func @addf_modes(%a : vector<5xf32>, %b : f64) -> (vector<5xf32>, f64) {
  // CHECK-COUNT-2: nvvm.addf {{.*}} rnd = <rz> sat = <sat> ftz = true : vector<2xf32>
  // CHECK: nvvm.addf {{.*}} rnd = <rz> sat = <sat> ftz = true : f32
  // CHECK: nvvm.addf {{.*}} rnd = <rm> : f64
  %0 = nvgpu.addf %a, %a <{rnd = #nvvm.fp_rnd_mode<rz>, sat = #nvvm.sat_mode<sat>, ftz = true}> : vector<5xf32>
  %1 = nvgpu.addf %b, %b <{rnd = #nvvm.fp_rnd_mode<rm>}> : f64
  return %0, %1 : vector<5xf32>, f64
}

// -----

// CHECK-E2E-LABEL: @e2e_addf_v2x3f16
// CHECK-E2E-NOT: vector.
// CHECK-E2E-COUNT-3: nvvm.addf {{.*}} : vector<2xf16>
// CHECK-E2E-NOT: vector.
// CHECK-E2E: return
func.func @e2e_addf_v2x3f16(%a : vector<2x3xf16>, %b : vector<2x3xf16>)
    -> vector<2x3xf16> {
  %0 = nvgpu.addf %a, %b : vector<2x3xf16>
  return %0 : vector<2x3xf16>
}
