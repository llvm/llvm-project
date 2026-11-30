// RUN: mlir-opt -int-range-optimizations --split-input-file %s | FileCheck %s

// CHECK-LABEL: @dim_const
// CHECK: %[[ret:.+]] = arith.constant 3 : index
// CHECK: return %[[ret]]
func.func @dim_const(%t: tensor<3x5xi32>) -> index {
  %c0 = arith.constant 0 : index
  %0 = tensor.dim %t, %c0 : tensor<3x5xi32>
  return %0 : index
}

// -----

// CHECK-LABEL: @dim_any_static
// CHECK: %[[op:.+]] = tensor.dim
// CHECK: %[[ret:.+]] = test.reflect_bounds <umin = 3 : index, umax = 5 : index, smin = 3 : index, smax = 5 : index> %[[op]]
// CHECK: return %[[ret]]
func.func @dim_any_static(%t: tensor<3x5xi32>, %x: index) -> index {
  %0 = tensor.dim %t, %x : tensor<3x5xi32>
  %1 = test.reflect_bounds %0 : index
  return %1 : index
}

// -----

// CHECK-LABEL: @dim_dynamic
// CHECK: %[[op:.+]] = tensor.dim
// CHECK: %[[ret:.+]] = test.reflect_bounds <umin = 0 : index, umax = 9223372036854775807 : index, smin = 0 : index, smax = 9223372036854775807 : index> %[[op]]
// CHECK: return %[[ret]]
func.func @dim_dynamic(%t: tensor<?x5xi32>) -> index {
  %c0 = arith.constant 0 : index
  %0 = tensor.dim %t, %c0 : tensor<?x5xi32>
  %1 = test.reflect_bounds %0 : index
  return %1 : index
}

// -----

// CHECK-LABEL: @dim_any_dynamic
// CHECK: %[[op:.+]] = tensor.dim
// CHECK: %[[ret:.+]] = test.reflect_bounds <umin = 0 : index, umax = 9223372036854775807 : index, smin = 0 : index, smax = 9223372036854775807 : index> %[[op]]
// CHECK: return %[[ret]]
func.func @dim_any_dynamic(%t: tensor<?x5xi32>, %x: index) -> index {
  %0 = tensor.dim %t, %x : tensor<?x5xi32>
  %1 = test.reflect_bounds %0 : index
  return %1 : index
}

// -----

// CHECK-LABEL: @dim_some_omitting_dynamic
// CHECK: %[[op:.+]] = tensor.dim
// CHECK: %[[ret:.+]] = test.reflect_bounds <umin = 3 : index, umax = 5 : index, smin = 3 : index, smax = 5 : index> %[[op]]
// CHECK: return %[[ret]]
func.func @dim_some_omitting_dynamic(%t: tensor<?x3x5xi32>, %x: index) -> index {
  %c1 = arith.constant 1 : index
  %0 = arith.maxsi %x, %c1 : index
  %1 = tensor.dim %t, %0 : tensor<?x3x5xi32>
  %2 = test.reflect_bounds %1 : index
  return %2 : index
}

// -----

// CHECK-LABEL: @dim_unranked
// CHECK: %[[op:.+]] = tensor.dim
// CHECK: %[[ret:.+]] = test.reflect_bounds <umin = 0 : index, umax = 9223372036854775807 : index, smin = 0 : index, smax = 9223372036854775807 : index> %[[op]]
// CHECK: return %[[ret]]
func.func @dim_unranked(%t: tensor<*xi32>) -> index {
  %c0 = arith.constant 0 : index
  %0 = tensor.dim %t, %c0 : tensor<*xi32>
  %1 = test.reflect_bounds %0 : index
  return %1 : index
}

// -----

// CHECK-LABEL: @extract_from_elements
// CHECK: %[[op:.+]] = tensor.extract
// CHECK: %[[ret:.+]] = test.reflect_bounds <umin = 2 : index, umax = 7 : index, smin = 2 : index, smax = 7 : index> %[[op]]
// CHECK: return %[[ret]]
func.func @extract_from_elements(%i: index) -> index {
  %0 = test.with_bounds <umin = 2 : index, umax = 3 : index, smin = 2 : index, smax = 3 : index> : index
  %1 = test.with_bounds <umin = 5 : index, umax = 7 : index, smin = 5 : index, smax = 7 : index> : index
  %2 = tensor.from_elements %0, %1 : tensor<2xindex>
  %3 = tensor.extract %2[%i] : tensor<2xindex>
  %4 = test.reflect_bounds %3 : index
  return %4 : index
}

// -----

// Ranges propagate through elementwise arith ops on rank-0 tensors.

// CHECK-LABEL: @extract_rank0_arith
// CHECK: %[[op:.+]] = tensor.extract
// CHECK: %[[ret:.+]] = test.reflect_bounds <umin = 3 : index, umax = 4 : index, smin = 3 : index, smax = 4 : index> %[[op]]
// CHECK: return %[[ret]]
func.func @extract_rank0_arith() -> index {
  %c1 = arith.constant dense<1> : tensor<index>
  %0 = test.with_bounds <umin = 2 : index, umax = 3 : index, smin = 2 : index, smax = 3 : index> : index
  %1 = tensor.from_elements %0 : tensor<index>
  %2 = arith.addi %1, %c1 : tensor<index>
  %3 = tensor.extract %2[] : tensor<index>
  %4 = test.reflect_bounds %3 : index
  return %4 : index
}

// -----

// CHECK-LABEL: @extract_insert_splat
// CHECK: %[[op:.+]] = tensor.extract
// CHECK: %[[ret:.+]] = test.reflect_bounds <umin = 1 : index, umax = 12 : index, smin = 1 : index, smax = 12 : index> %[[op]]
// CHECK: return %[[ret]]
func.func @extract_insert_splat(%i: index, %j: index, %n: index) -> index {
  %0 = test.with_bounds <umin = 1 : index, umax = 2 : index, smin = 1 : index, smax = 2 : index> : index
  %1 = test.with_bounds <umin = 10 : index, umax = 12 : index, smin = 10 : index, smax = 12 : index> : index
  %2 = tensor.splat %0[%n] : tensor<?xindex>
  %3 = tensor.insert %1 into %2[%i] : tensor<?xindex>
  %4 = tensor.extract %3[%j] : tensor<?xindex>
  %5 = test.reflect_bounds %4 : index
  return %5 : index
}

// -----

// Materialize constant ranges as dense constants only for statically shaped
// tensors.

// CHECK-LABEL: @splat_constant
// CHECK-DAG: %[[static:.+]] = arith.constant dense<3> : tensor<4xi32>
// CHECK-DAG: %[[dynamic:.+]] = tensor.splat
// CHECK: return %[[static]], %[[dynamic]]
func.func @splat_constant(%n: index) -> (tensor<4xi32>, tensor<?xi32>) {
  %c3 = arith.constant 3 : i32
  %0 = tensor.splat %c3 : tensor<4xi32>
  %1 = tensor.splat %c3[%n] : tensor<?xi32>
  return %0, %1 : tensor<4xi32>, tensor<?xi32>
}

// -----

// CHECK-LABEL: @from_elements_empty
// CHECK: %[[op:.+]] = tensor.extract
// CHECK: %[[ret:.+]] = test.reflect_bounds <umin = 0 : ui8, umax = 255 : ui8, smin = -128 : si8, smax = 127 : si8> %[[op]]
// CHECK: return %[[ret]]
func.func @from_elements_empty(%i: index) -> i8 {
  %0 = tensor.from_elements : tensor<0xi8>
  %1 = tensor.extract %0[%i] : tensor<0xi8>
  %2 = test.reflect_bounds %1 : i8
  return %2 : i8
}

// -----

// Ranges propagate through tensors with integer vector elements. Extracted
// constant vectors fold to constants, while tensor-of-vector values are not
// materialized as dense constants.

// CHECK-LABEL: @tensor_of_vector_constant
// CHECK-DAG: %[[c1:.+]] = arith.constant dense<1> : vector<2xi32>
// CHECK-DAG: %[[c2:.+]] = arith.constant dense<2> : vector<2xi32>
// CHECK: %[[splat:.+]] = tensor.splat %[[c1]] : tensor<4xvector<2xi32>>
// CHECK: %[[ins:.+]] = tensor.insert %[[c1]] into %{{.*}} : tensor<4xvector<2xi32>>
// CHECK: %[[e1:.+]] = tensor.extract %[[ins]]
// CHECK: %[[sum:.+]] = arith.addi %[[c2]], %[[e1]] : vector<2xi32>
// CHECK: return %[[splat]], %[[sum]]
func.func @tensor_of_vector_constant(%t: tensor<4xvector<2xi32>>, %i: index) -> (tensor<4xvector<2xi32>>, vector<2xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant dense<1> : vector<2xi32>
  %0 = tensor.splat %c1 : tensor<4xvector<2xi32>>
  %1 = tensor.insert %c1 into %t[%i] : tensor<4xvector<2xi32>>
  %2 = tensor.from_elements %c1 : tensor<1xvector<2xi32>>
  %e0 = tensor.extract %0[%i] : tensor<4xvector<2xi32>>
  %e1 = tensor.extract %1[%i] : tensor<4xvector<2xi32>>
  %e2 = tensor.extract %2[%c0] : tensor<1xvector<2xi32>>
  %sum0 = arith.addi %e0, %e2 : vector<2xi32>
  %sum1 = arith.addi %sum0, %e1 : vector<2xi32>
  return %0, %sum1 : tensor<4xvector<2xi32>>, vector<2xi32>
}

// -----

// CHECK-LABEL: @tensor_of_vector_bounds
// CHECK: %[[e0:.+]] = tensor.extract
// CHECK: %[[r0:.+]] = test.reflect_bounds <umin = 1 : ui32, umax = 12 : ui32, smin = 1 : si32, smax = 12 : si32> %[[e0]]
// CHECK: %[[e1:.+]] = tensor.extract
// CHECK: %[[r1:.+]] = test.reflect_bounds <umin = 1 : ui32, umax = 7 : ui32, smin = 1 : si32, smax = 7 : si32> %[[e1]]
// CHECK: return %[[r0]], %[[r1]]
func.func @tensor_of_vector_bounds(%i: index, %j: index, %n: index) -> (vector<2xi32>, vector<2xi32>) {
  %0 = test.with_bounds <umin = 1 : ui32, umax = 2 : ui32, smin = 1 : si32, smax = 2 : si32> : vector<2xi32>
  %1 = test.with_bounds <umin = 5 : ui32, umax = 7 : ui32, smin = 5 : si32, smax = 7 : si32> : vector<2xi32>
  %2 = test.with_bounds <umin = 10 : ui32, umax = 12 : ui32, smin = 10 : si32, smax = 12 : si32> : vector<2xi32>
  %splat = tensor.splat %0[%n] : tensor<?xvector<2xi32>>
  %ins = tensor.insert %2 into %splat[%i] : tensor<?xvector<2xi32>>
  %e0 = tensor.extract %ins[%j] : tensor<?xvector<2xi32>>
  %r0 = test.reflect_bounds %e0 : vector<2xi32>
  %from = tensor.from_elements %0, %1 : tensor<2xvector<2xi32>>
  %e1 = tensor.extract %from[%i] : tensor<2xvector<2xi32>>
  %r1 = test.reflect_bounds %e1 : vector<2xi32>
  return %r0, %r1 : vector<2xi32>, vector<2xi32>
}

// -----

// CHECK-LABEL: @tensor_of_float_vector
// CHECK: %[[e:.+]] = tensor.extract
// CHECK: return %[[e]]
func.func @tensor_of_float_vector(%t: tensor<4xvector<2xf32>>, %i: index) -> vector<2xf32> {
  %c1 = arith.constant dense<1.0> : vector<2xf32>
  %0 = tensor.insert %c1 into %t[%i] : tensor<4xvector<2xf32>>
  %e = tensor.extract %0[%i] : tensor<4xvector<2xf32>>
  return %e : vector<2xf32>
}

// -----

// Non-signless integer tensors cannot materialize as arith.constant, so the
// pass leaves them unchanged and converges.

// CHECK-LABEL: @splat_unsigned
// CHECK: %[[c:.+]] = "test.constant"() <{value = 3 : ui32}> : () -> ui32
// CHECK: %[[s:.+]] = tensor.splat %[[c]] : tensor<4xui32>
// CHECK: return %[[s]]
func.func @splat_unsigned() -> tensor<4xui32> {
  %0 = test.with_bounds <umin = 3 : ui32, umax = 3 : ui32, smin = 3 : si32, smax = 3 : si32> : ui32
  %1 = tensor.splat %0 : tensor<4xui32>
  return %1 : tensor<4xui32>
}
