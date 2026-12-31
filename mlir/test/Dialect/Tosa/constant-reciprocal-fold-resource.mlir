// RUN: mlir-opt --tosa-layerwise-constant-fold %s | FileCheck %s

// A single-use resource-backed scale folds by default.
// CHECK-LABEL: @reciprocal_resource
func.func @reciprocal_resource() -> tensor<2x1xf32> {
  // CHECK: %[[RESULT:.*]] = tosa.const values(dense<{{\[\[}}5.000000e-01], [2.500000e-01]]> : tensor<2x1xf32>)
  // CHECK-NEXT: return %[[RESULT]]
  %input = tosa.const values(dense_resource<scales> : tensor<2x1xf32>) : () -> tensor<2x1xf32>
  %result = tosa.reciprocal %input : (tensor<2x1xf32>) -> tensor<2x1xf32>
  return %result : tensor<2x1xf32>
}

// Keep shared non-splat inputs to avoid increasing constant storage.
// CHECK-LABEL: @reciprocal_shared_resource
func.func @reciprocal_shared_resource() -> (tensor<2x1xf32>, tensor<2x1xf32>, tensor<2x1xf32>) {
  // CHECK-DAG: %[[INPUT:.*]] = tosa.const values(dense_resource<scales> : tensor<2x1xf32>)
  // CHECK: %[[RESULT:.*]] = tosa.reciprocal %[[INPUT]]
  // CHECK: return %[[INPUT]], %[[RESULT]], %[[RESULT]]
  %input = tosa.const values(dense_resource<scales> : tensor<2x1xf32>) : () -> tensor<2x1xf32>
  %result = tosa.reciprocal %input : (tensor<2x1xf32>) -> tensor<2x1xf32>
  return %input, %result, %result : tensor<2x1xf32>, tensor<2x1xf32>, tensor<2x1xf32>
}

// Resource splats have negligible memory cost, including with shared inputs.
// CHECK-LABEL: @reciprocal_shared_resource_splat
func.func @reciprocal_shared_resource_splat() -> (tensor<197x1xf32>, tensor<197x1xf32>) {
  // CHECK-DAG: %[[INPUT:.*]] = tosa.const values(dense_resource<splat> : tensor<197x1xf32>)
  // CHECK-DAG: %[[RESULT:.*]] = tosa.const values(dense<2.500000e-01> : tensor<197x1xf32>)
  // CHECK: return %[[INPUT]], %[[RESULT]]
  %input = tosa.const values(dense_resource<splat> : tensor<197x1xf32>) : () -> tensor<197x1xf32>
  %result = tosa.reciprocal %input : (tensor<197x1xf32>) -> tensor<197x1xf32>
  return %input, %result : tensor<197x1xf32>, tensor<197x1xf32>
}

// Decode the original bit patterns and evaluate with TOSA's APFloat helper.
// CHECK-LABEL: @reciprocal_resource_special_values
func.func @reciprocal_resource_special_values() -> tensor<7xf32> {
  // CHECK: %[[RESULT:.*]] = tosa.const values(dense<[0x7F800000, 0xFF800000, 0.000000e+00, -0.000000e+00, 0x7FC00000, 0x7F800000, 2.93873588E-39]> : tensor<7xf32>)
  // CHECK-NEXT: return %[[RESULT]]
  %input = tosa.const values(dense_resource<special> : tensor<7xf32>) : () -> tensor<7xf32>
  %result = tosa.reciprocal %input : (tensor<7xf32>) -> tensor<7xf32>
  return %result : tensor<7xf32>
}

// CHECK-LABEL: @reciprocal_resource_rounding
func.func @reciprocal_resource_rounding() -> tensor<2xf32> {
  // CHECK: %[[RESULT:.*]] = tosa.const values(dense<[0.333333343, -0.333333343]> : tensor<2xf32>)
  // CHECK-NEXT: return %[[RESULT]]
  %input = tosa.const values(dense_resource<rounding> : tensor<2xf32>) : () -> tensor<2xf32>
  %result = tosa.reciprocal %input : (tensor<2xf32>) -> tensor<2xf32>
  return %result : tensor<2xf32>
}

// Fold successive reciprocal operations in the same greedy pass.
// CHECK-LABEL: @reciprocal_resource_consecutive
func.func @reciprocal_resource_consecutive() -> tensor<2x1xf32> {
  // CHECK: %[[RESULT:.*]] = tosa.const values(dense<{{\[\[}}2.000000e+00], [4.000000e+00]]> : tensor<2x1xf32>)
  // CHECK-NEXT: return %[[RESULT]]
  %input = tosa.const values(dense_resource<scales> : tensor<2x1xf32>) : () -> tensor<2x1xf32>
  %first = tosa.reciprocal %input : (tensor<2x1xf32>) -> tensor<2x1xf32>
  %result = tosa.reciprocal %first : (tensor<2x1xf32>) -> tensor<2x1xf32>
  return %result : tensor<2x1xf32>
}

// Resource decoding also preserves the other supported floating-point types.
// CHECK-LABEL: @reciprocal_resource_f16
func.func @reciprocal_resource_f16() -> tensor<2xf16> {
  // CHECK: %[[RESULT:.*]] = tosa.const values(dense<[5.000000e-01, 2.500000e-01]> : tensor<2xf16>)
  // CHECK-NEXT: return %[[RESULT]]
  %input = tosa.const values(dense_resource<half> : tensor<2xf16>) : () -> tensor<2xf16>
  %result = tosa.reciprocal %input : (tensor<2xf16>) -> tensor<2xf16>
  return %result : tensor<2xf16>
}

// CHECK-LABEL: @reciprocal_resource_bf16
func.func @reciprocal_resource_bf16() -> tensor<2xbf16> {
  // CHECK: %[[RESULT:.*]] = tosa.const values(dense<[5.000000e-01, 2.500000e-01]> : tensor<2xbf16>)
  // CHECK-NEXT: return %[[RESULT]]
  %input = tosa.const values(dense_resource<bfloat> : tensor<2xbf16>) : () -> tensor<2xbf16>
  %result = tosa.reciprocal %input : (tensor<2xbf16>) -> tensor<2xbf16>
  return %result : tensor<2xbf16>
}

// CHECK-LABEL: @reciprocal_resource_f64
func.func @reciprocal_resource_f64() -> tensor<2xf64> {
  // CHECK: %[[RESULT:.*]] = tosa.const values(dense<[5.000000e-01, 2.500000e-01]> : tensor<2xf64>)
  // CHECK-NEXT: return %[[RESULT]]
  %input = tosa.const values(dense_resource<double> : tensor<2xf64>) : () -> tensor<2xf64>
  %result = tosa.reciprocal %input : (tensor<2xf64>) -> tensor<2xf64>
  return %result : tensor<2xf64>
}

// Missing resource contents cannot be evaluated.
// CHECK-LABEL: @reciprocal_resource_unavailable
func.func @reciprocal_resource_unavailable() -> tensor<2xf32> {
  // CHECK: %[[INPUT:.*]] = tosa.const values(dense_resource<unavailable> : tensor<2xf32>)
  // CHECK-NEXT: %[[RESULT:.*]] = tosa.reciprocal %[[INPUT]]
  // CHECK-NEXT: return %[[RESULT]]
  %input = tosa.const values(dense_resource<unavailable> : tensor<2xf32>) : () -> tensor<2xf32>
  %result = tosa.reciprocal %input : (tensor<2xf32>) -> tensor<2xf32>
  return %result : tensor<2xf32>
}

// Resource data with a dynamic shape cannot be decoded as dense elements.
// CHECK-LABEL: @reciprocal_resource_dynamic
func.func @reciprocal_resource_dynamic() -> tensor<?xf32> {
  // CHECK: %[[INPUT:.*]] = tosa.const values(dense_resource<scales> : tensor<?xf32>)
  // CHECK-NEXT: %[[RESULT:.*]] = tosa.reciprocal %[[INPUT]]
  // CHECK-NEXT: return %[[RESULT]]
  %input = tosa.const values(dense_resource<scales> : tensor<?xf32>) : () -> tensor<?xf32>
  %result = tosa.reciprocal %input : (tensor<?xf32>) -> tensor<?xf32>
  return %result : tensor<?xf32>
}

// CHECK-LABEL: @reciprocal_resource_unranked
func.func @reciprocal_resource_unranked() -> tensor<*xf32> {
  // CHECK: %[[INPUT:.*]] = tosa.const values(dense_resource<scales> : tensor<*xf32>)
  // CHECK-NEXT: %[[RESULT:.*]] = tosa.reciprocal %[[INPUT]]
  // CHECK-NEXT: return %[[RESULT]]
  %input = tosa.const values(dense_resource<scales> : tensor<*xf32>) : () -> tensor<*xf32>
  %result = tosa.reciprocal %input : (tensor<*xf32>) -> tensor<*xf32>
  return %result : tensor<*xf32>
}

// The resource must contain a splat or exactly the tensor's element count.
// CHECK-LABEL: @reciprocal_resource_invalid_size
func.func @reciprocal_resource_invalid_size() -> tensor<3xf32> {
  // CHECK: %[[INPUT:.*]] = tosa.const values(dense_resource<scales> : tensor<3xf32>)
  // CHECK-NEXT: %[[RESULT:.*]] = tosa.reciprocal %[[INPUT]]
  // CHECK-NEXT: return %[[RESULT]]
  %input = tosa.const values(dense_resource<scales> : tensor<3xf32>) : () -> tensor<3xf32>
  %result = tosa.reciprocal %input : (tensor<3xf32>) -> tensor<3xf32>
  return %result : tensor<3xf32>
}

{-#
  dialect_resources: {
    builtin: {
      scales: "0x040000000000004000008040",
      splat: "0x0400000000008040",
      special: "0x0400000000000000000000800000807F000080FF0000C07F01000000FFFF7F7F",
      rounding: "0x0400000000004040000040C0",
      half: "0x0200000000400044",
      bfloat: "0x0200000000408040",
      double: "0x0800000000000000000000400000000000001040"
    }
  }
#-}
