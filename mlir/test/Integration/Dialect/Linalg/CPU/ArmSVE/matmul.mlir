// DEFINE: %{compile} =  mlir-opt %s \
// DEFINE:    -transform-interpreter -test-transform-dialect-erase-schedule \
// DEFINE:    -one-shot-bufferize="bufferize-function-boundaries" -buffer-deallocation-pipeline \
// DEFINE:    -convert-bufferization-to-memref -cse -canonicalize -convert-vector-to-scf -arm-sve-legalize-vector-storage \
// DEFINE:    -convert-vector-to-llvm="enable-arm-sve" -test-lower-to-llvm -o %t
// DEFINE: %{entry_point} = matmul_f32
// DEFINE: %{run} = %mcr_aarch64_cmd %t -e %{entry_point} -entry-point-result=void --march=aarch64 --mattr="+sve"\
// DEFINE:    -shared-libs=%native_mlir_runner_utils,%native_mlir_c_runner_utils

// RUN: %{compile}
// RUN: FileCheck %s --input-file=%t --check-prefix=CHECK-IR

// RUN: %{run} | FileCheck %s --check-prefix=F32

// REDEFINE: %{entry_point} = matmul_mixed_ty
// RUN: %{run} | FileCheck %s --check-prefix=MIXED

//===----------------------------------------------------------------------===//
/// HIGH-LEVEL OVERVIEW
///
/// End-to-end test for `linalg.matmul` on dynamic shapes, tiled and vectorized
/// for SVE: f32 accumulating to f32, and i8 accumulating to i32. Both variants
/// use the same matrix entries as ../ArmNeon/matmul-f32.mlir, including the
/// nonzero initial accumulator.
///
/// The matrix creation helpers cast the inputs to dynamic shapes. The tile
/// sizes (8, [8], 4) don't evenly divide the matrix dimensions (5, 15, 3), so
/// the test exercises masked vectorization with masks computed from runtime
/// dimensions and the SVE vector length.
///
/// The f32 contractions lower to indexed FMLAs; integer contractions use
/// outer products because indexed MLAs [1] are not supported yet.
///
/// [1] https://support.arm.com/documentation/111181/2025-09_ASL1/SVE-Instructions/MLA--indexed---Multiply-add-by-indexed-element-
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// @matmul_f32
//
// Computes matrix multiplication with f32 inputs and an f32 accumulator.
//===----------------------------------------------------------------------===//
// CHECK-IR-LABEL: llvm.func @matmul_f32
// CHECK-IR-COUNT-64: arm_sve.intr.fmla.lane
func.func @matmul_f32() {
  %A, %B, %C_in = func.call @create_matrices_f32()
    : () -> (tensor<?x?xf32>, tensor<?x?xf32>, tensor<?x?xf32>)

  // Matmul
  %C_out = linalg.matmul ins(%A, %B: tensor<?x?xf32>, tensor<?x?xf32>) outs(%C_in: tensor<?x?xf32>) -> tensor<?x?xf32>

  // Print and verify the output
  // F32-LABEL: SVE: START OF TEST OUTPUT
  vector.print str "SVE: START OF TEST OUTPUT\n"

  // F32-NEXT: Unranked Memref {{.*}} rank = 2 offset = 0 sizes = [5, 15] strides = [15, 1] data =
  // F32-NEXT:  [23,   55,   87,   119,   151,   183,   215,   247,   279,   311,   343,   375,   407,   439,   471]
  // F32-NEXT:  [30,   71,   112,   153,   194,   235,   276,   317,   358,   399,   440,   481,   522,   563,   604]
  // F32-NEXT:  [37,   87,   137,   187,   237,   287,   337,   387,   437,   487,   537,   587,   637,   687,   737]
  // F32-NEXT:  [44,   103,   162,   221,   280,   339,   398,   457,   516,   575,   634,   693,   752,   811,   870]
  // F32-NEXT:  [51,   119,   187,   255,   323,   391,   459,   527,   595,   663,   731,   799,   867,   935,   1003]
  %xf = tensor.cast %C_out : tensor<?x?xf32> to tensor<*xf32>
  call @printMemrefF32(%xf) : (tensor<*xf32>) -> ()

  // F32-NEXT: SVE: END OF TEST OUTPUT
  vector.print str "SVE: END OF TEST OUTPUT\n"

  return
}

//===----------------------------------------------------------------------===//
// @matmul_mixed_ty
//
// Computes matrix multiplication with i8 inputs and an i32 accumulator.
//===----------------------------------------------------------------------===//
func.func @matmul_mixed_ty() {
  %A, %B, %C_in = func.call @create_matrices_mixed_ty()
    : () -> (tensor<?x?xi8>, tensor<?x?xi8>, tensor<?x?xi32>)

  // Matmul
  %C_out = linalg.matmul ins(%A, %B: tensor<?x?xi8>, tensor<?x?xi8>) outs(%C_in: tensor<?x?xi32>) -> tensor<?x?xi32>

  // Print and verify the output
  // MIXED-LABEL: SVE: START OF TEST OUTPUT
  vector.print str "SVE: START OF TEST OUTPUT\n"

  // MIXED-NEXT: Unranked Memref {{.*}} rank = 2 offset = 0 sizes = [5, 15] strides = [15, 1] data =
  // MIXED-NEXT:  [23,   55,   87,   119,   151,   183,   215,   247,   279,   311,   343,   375,   407,   439,   471]
  // MIXED-NEXT:  [30,   71,   112,   153,   194,   235,   276,   317,   358,   399,   440,   481,   522,   563,   604]
  // MIXED-NEXT:  [37,   87,   137,   187,   237,   287,   337,   387,   437,   487,   537,   587,   637,   687,   737]
  // MIXED-NEXT:  [44,   103,   162,   221,   280,   339,   398,   457,   516,   575,   634,   693,   752,   811,   870]
  // MIXED-NEXT:  [51,   119,   187,   255,   323,   391,   459,   527,   595,   663,   731,   799,   867,   935,   1003]
  %xf = tensor.cast %C_out : tensor<?x?xi32> to tensor<*xi32>
  call @printMemrefI32(%xf) : (tensor<*xi32>) -> ()

  // MIXED-NEXT: SVE: END OF TEST OUTPUT
  vector.print str "SVE: END OF TEST OUTPUT\n"

  return
}

//===----------------------------------------------------------------------===//
// @create_matrices_f32
//
// Creates the input matrices and casts them to dynamic shapes so the caller
// computes loop bounds and masks from runtime dimensions.
//===----------------------------------------------------------------------===//
func.func private @create_matrices_f32() -> (tensor<?x?xf32>, tensor<?x?xf32>, tensor<?x?xf32>) {
  %A = arith.constant dense<[
    [1.0, 3.0, 5.0],
    [2.0, 4.0, 6.0],
    [3.0, 5.0, 7.0],
    [4.0, 6.0, 8.0],
    [5.0, 7.0, 9.0]
  ]> : tensor<5x3xf32>
  %B = arith.constant dense<[
    [1.0, 4.0, 7.0, 10.0, 13.0, 16.0, 19.0, 22.0, 25.0, 28.0, 31.0, 34.0, 37.0, 40.0, 43.0],
    [2.0, 5.0, 8.0, 11.0, 14.0, 17.0, 20.0, 23.0, 26.0, 29.0, 32.0, 35.0, 38.0, 41.0, 44.0],
    [3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0, 27.0, 30.0, 33.0, 36.0, 39.0, 42.0, 45.0]
  ]> : tensor<3x15xf32>
  %C = arith.constant dense<[
    [1.0, 6.0, 11.0, 16.0, 21.0, 26.0, 31.0, 36.0, 41.0, 46.0, 51.0, 56.0, 61.0, 66.0, 71.0],
    [2.0, 7.0, 12.0, 17.0, 22.0, 27.0, 32.0, 37.0, 42.0, 47.0, 52.0, 57.0, 62.0, 67.0, 72.0],
    [3.0, 8.0, 13.0, 18.0, 23.0, 28.0, 33.0, 38.0, 43.0, 48.0, 53.0, 58.0, 63.0, 68.0, 73.0],
    [4.0, 9.0, 14.0, 19.0, 24.0, 29.0, 34.0, 39.0, 44.0, 49.0, 54.0, 59.0, 64.0, 69.0, 74.0],
    [5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 65.0, 70.0, 75.0]
  ]> : tensor<5x15xf32>

  %A_dyn = tensor.cast %A : tensor<5x3xf32> to tensor<?x?xf32>
  %B_dyn = tensor.cast %B : tensor<3x15xf32> to tensor<?x?xf32>
  %C_dyn = tensor.cast %C : tensor<5x15xf32> to tensor<?x?xf32>
  return %A_dyn, %B_dyn, %C_dyn : tensor<?x?xf32>, tensor<?x?xf32>, tensor<?x?xf32>
}

//===----------------------------------------------------------------------===//
// @create_matrices_mixed_ty
//
// Creates the input matrices and casts them to dynamic shapes so the caller
// computes loop bounds and masks from runtime dimensions.
//===----------------------------------------------------------------------===//
func.func private @create_matrices_mixed_ty() -> (tensor<?x?xi8>, tensor<?x?xi8>, tensor<?x?xi32>) {
  %A = arith.constant dense<[
    [1, 3, 5],
    [2, 4, 6],
    [3, 5, 7],
    [4, 6, 8],
    [5, 7, 9]
  ]> : tensor<5x3xi8>
  %B = arith.constant dense<[
    [1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 37, 40, 43],
    [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38, 41, 44],
    [3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45]
  ]> : tensor<3x15xi8>
  %C = arith.constant dense<[
    [1, 6, 11, 16, 21, 26, 31, 36, 41, 46, 51, 56, 61, 66, 71],
    [2, 7, 12, 17, 22, 27, 32, 37, 42, 47, 52, 57, 62, 67, 72],
    [3, 8, 13, 18, 23, 28, 33, 38, 43, 48, 53, 58, 63, 68, 73],
    [4, 9, 14, 19, 24, 29, 34, 39, 44, 49, 54, 59, 64, 69, 74],
    [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75]
  ]> : tensor<5x15xi32>

  %A_dyn = tensor.cast %A : tensor<5x3xi8> to tensor<?x?xi8>
  %B_dyn = tensor.cast %B : tensor<3x15xi8> to tensor<?x?xi8>
  %C_dyn = tensor.cast %C : tensor<5x15xi32> to tensor<?x?xi32>
  return %A_dyn, %B_dyn, %C_dyn : tensor<?x?xi8>, tensor<?x?xi8>, tensor<?x?xi32>
}

//===----------------------------------------------------------------------===//
// TD Sequence
//===----------------------------------------------------------------------===//
module attributes {transform.with_named_sequence} {
  // A sequence that will tile and vectorise a Matmul Op
  transform.named_sequence @tile_and_vectorize_matmul(%func
    : !transform.op<"func.func"> {transform.readonly}) {

    // Step 0: Get a handle to the matmul Op
    %matmul = transform.structured.match ops{["linalg.matmul"]} in %func
      : (!transform.op<"func.func">) -> !transform.any_op

    // Step 1: Tile
    %tiled_matmul, %loops:3 = transform.structured.tile_using_for %matmul tile_sizes [8, [8], 4]
      : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)

    // Step 2: Vectorize
    transform.structured.vectorize %tiled_matmul vector_sizes [8, [8], 4] create_named_contraction : !transform.any_op

    // Step 3: Simplify transfers and remove compute masks. Masked reads pad
    // with zeros, and masked writes discard results outside the output shape.
    transform.apply_patterns to %func {
      transform.apply_patterns.vector.transfer_permutation_patterns
      transform.apply_patterns.vector.lower_masked_transfers
      transform.apply_patterns.vector.sink_ops
      transform.apply_patterns.vector.remove_masks_from_compute_ops
    } : !transform.op<"func.func">

    // Step 4: Unroll to one row and lower f32 contractions to indexed FMLAs.
    // Note: Integer indexed MLAs [1] are left as TODO.
    transform.apply_patterns to %func {
      transform.apply_patterns.vector.unroll_contract [1, 8, 4]
      transform.apply_patterns.arm_sve.vector_contract_to_indexed_fmla
    } : !transform.op<"func.func">

    // Step 5: Lower the remaining integer contractions via outer products.
    transform.apply_patterns to %func {
      transform.apply_patterns.vector.lower_contraction lowering_strategy = "outerproduct"
      transform.apply_patterns.vector.lower_outerproduct
    } : !transform.op<"func.func">

    transform.yield
  }

  // A sequence that goes over all functions in this module and applies
  // "tile_and_vectorize_matmul"
  transform.named_sequence @__transform_main(%module: !transform.any_op {transform.readonly}) {
    %funcs = transform.structured.match ops{["func.func"]} in %module
        : (!transform.any_op) -> !transform.op<"func.func">

    transform.foreach %funcs : !transform.op<"func.func"> {
      ^bb2(%func : !transform.op<"func.func">):
        transform.include @tile_and_vectorize_matmul failures(propagate)
        (%func) : (!transform.op<"func.func">) -> ()
    }
    transform.yield
  }
}

//===----------------------------------------------------------------------===//
// Function signatures
//===----------------------------------------------------------------------===//
func.func private @printMemrefF32(%ptr : tensor<*xf32>)
func.func private @printMemrefI32(%ptr : tensor<*xi32>)
