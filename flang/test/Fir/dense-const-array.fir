// RUN: fir-opt --fir-to-llvm-ir="target=x86_64-unknown-linux-gnu" %s | FileCheck %s

fir.global @const_i32 : tuple<!fir.array<4xi32>> {
  %0 = fir.zero_bits tuple<!fir.array<4xi32>>
  %1 = fir.dense_const_array dense<[1, 2, 3, 4]> : tensor<4xi32> : <4xi32>
  %2 = fir.insert_value %0, %1, [0 : index] : (tuple<!fir.array<4xi32>>, !fir.array<4xi32>) -> tuple<!fir.array<4xi32>>
  fir.has_value %2 : tuple<!fir.array<4xi32>>
}

// CHECK-LABEL: llvm.mlir.global external @const_i32()
// CHECK:         %[[C:.*]] = llvm.mlir.constant(dense<[1, 2, 3, 4]> : tensor<4xi32>) : !llvm.array<4 x i32>
// CHECK:         %[[R:.*]] = llvm.insertvalue %[[C]], %{{.*}}[0] : !llvm.struct<(array<4 x i32>)>
// CHECK:         llvm.return %[[R]] : !llvm.struct<(array<4 x i32>)>

fir.global @const_f32_2d : tuple<!fir.array<2x3xf32>> {
  %0 = fir.zero_bits tuple<!fir.array<2x3xf32>>
  %1 = fir.dense_const_array dense<[[-0.000000e+00, 1.000000e+00], [2.000000e+00, 3.000000e+00], [4.000000e+00, 5.000000e+00]]> : tensor<3x2xf32> : <2x3xf32>
  %2 = fir.insert_value %0, %1, [0 : index] : (tuple<!fir.array<2x3xf32>>, !fir.array<2x3xf32>) -> tuple<!fir.array<2x3xf32>>
  fir.has_value %2 : tuple<!fir.array<2x3xf32>>
}

// CHECK-LABEL: llvm.mlir.global external @const_f32_2d()
// CHECK:         %[[C:.*]] = llvm.mlir.constant(dense<{{\[\[}}-0.000000e+00, 1.000000e+00], [2.000000e+00, 3.000000e+00], [4.000000e+00, 5.000000e+00]]> : tensor<3x2xf32>) : !llvm.array<3 x array<2 x f32>>
// CHECK:         %[[R:.*]] = llvm.insertvalue %[[C]], %{{.*}}[0] : !llvm.struct<(array<3 x array<2 x f32>>)>
// CHECK:         llvm.return %[[R]] : !llvm.struct<(array<3 x array<2 x f32>>)>
