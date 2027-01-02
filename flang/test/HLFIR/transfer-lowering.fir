// Test hlfir.transfer operation lowering to inline code or runtime calls.
// RUN: fir-opt %s -lower-hlfir-intrinsics | FileCheck %s

// Scalar character MOLD: runtime call.
func.func @transfer_scalar_char(%source: !fir.ref<i64>, %mold: !fir.ref<!fir.char<1,8>>, %lhs: !fir.ref<!fir.char<1,8>>) {
  %0 = hlfir.transfer %source, %mold : (!fir.ref<i64>, !fir.ref<!fir.char<1,8>>) -> !hlfir.expr<!fir.char<1,8>>
  hlfir.assign %0 to %lhs : !hlfir.expr<!fir.char<1,8>>, !fir.ref<!fir.char<1,8>>
  hlfir.destroy %0 : !hlfir.expr<!fir.char<1,8>>
  return
}
// CHECK-LABEL: func.func @transfer_scalar_char(
// CHECK:         fir.call @_FortranATransfer(
// CHECK:         %[[RES:.*]]:2 = hlfir.declare %{{.*}} typeparams %{{.*}} uniq_name(".tmp.intrinsic_result") : (!fir.heap<!fir.char<1,8>>, index) -> (!fir.heap<!fir.char<1,8>>, !fir.heap<!fir.char<1,8>>)
// CHECK:         %[[EXPR:.*]] = hlfir.as_expr %[[RES]]#0 move %{{.*}} : (!fir.heap<!fir.char<1,8>>, i1) -> !hlfir.expr<!fir.char<1,8>>
// CHECK:         hlfir.assign %[[EXPR]] to %{{.*}} : !hlfir.expr<!fir.char<1,8>>, !fir.ref<!fir.char<1,8>>

// Trivial scalars of the same size: inlined by the intrinsic library.
func.func @transfer_scalar_trivial(%source: !fir.ref<f64>, %mold: i64) -> i64 {
  %0 = hlfir.transfer %source, %mold : (!fir.ref<f64>, i64) -> i64
  return %0 : i64
}
// CHECK-LABEL: func.func @transfer_scalar_trivial(
// CHECK-SAME:    %[[SOURCE:.*]]: !fir.ref<f64>,
// CHECK-NOT:     fir.call
// CHECK:         %[[LOAD:.*]] = fir.load %[[SOURCE]] : !fir.ref<f64>
// CHECK:         %[[CAST:.*]] = arith.bitcast %[[LOAD]] : f64 to i64
// CHECK:         return %[[CAST]] : i64

// Array MOLD: runtime call.
func.func @transfer_array_mold(%source: !fir.box<!fir.array<?x!fir.char<1,8>>>, %mold: !fir.ref<!fir.array<10xi64>>, %lhs: !fir.box<!fir.array<?xi64>>) {
  %0 = hlfir.transfer %source, %mold : (!fir.box<!fir.array<?x!fir.char<1,8>>>, !fir.ref<!fir.array<10xi64>>) -> !hlfir.expr<?xi64>
  hlfir.assign %0 to %lhs : !hlfir.expr<?xi64>, !fir.box<!fir.array<?xi64>>
  hlfir.destroy %0 : !hlfir.expr<?xi64>
  return
}
// CHECK-LABEL: func.func @transfer_array_mold(
// CHECK:         fir.call @_FortranATransfer(
// CHECK:         %[[RES:.*]]:2 = hlfir.declare %{{.*}}(%{{.*}}) uniq_name(".tmp.intrinsic_result") : (!fir.heap<!fir.array<?xi64>>, !fir.shapeshift<1>) -> (!fir.box<!fir.array<?xi64>>, !fir.heap<!fir.array<?xi64>>)
// CHECK:         hlfir.as_expr %[[RES]]#0 move %{{.*}} : (!fir.box<!fir.array<?xi64>>, i1) -> !hlfir.expr<?xi64>

// Polymorphic MOLD: runtime call.
func.func @transfer_polymorphic(%source: !fir.ref<i64>, %mold: !fir.class<!fir.type<t{a:i32,b:i32}>>, %lhs: !fir.ref<!fir.type<t{a:i32,b:i32}>>) {
  %0 = hlfir.transfer %source, %mold : (!fir.ref<i64>, !fir.class<!fir.type<t{a:i32,b:i32}>>) -> !hlfir.expr<!fir.type<t{a:i32,b:i32}>?>
  hlfir.assign %0 to %lhs : !hlfir.expr<!fir.type<t{a:i32,b:i32}>?>, !fir.ref<!fir.type<t{a:i32,b:i32}>>
  hlfir.destroy %0 : !hlfir.expr<!fir.type<t{a:i32,b:i32}>?>
  return
}
// CHECK-LABEL: func.func @transfer_polymorphic(
// CHECK-SAME:    %[[SOURCE:.*]]: !fir.ref<i64>, %[[MOLD:.*]]: !fir.class<!fir.type<t{a:i32,b:i32}>>,
// CHECK:         %[[RES_BOX:.*]] = fir.alloca !fir.class<!fir.heap<!fir.type<t{a:i32,b:i32}>>>
// CHECK:         %[[MOLD_NONE:.*]] = fir.convert %[[MOLD]] : (!fir.class<!fir.type<t{a:i32,b:i32}>>) -> !fir.box<none>
// CHECK:         fir.call @_FortranATransfer(%{{.*}}, %{{.*}}, %[[MOLD_NONE]], %{{.*}}, %{{.*}})
// CHECK:         hlfir.as_expr %{{.*}} move %{{.*}} : (!fir.class<!fir.type<t{a:i32,b:i32}>>, i1) -> !hlfir.expr<!fir.type<t{a:i32,b:i32}>?>

// SIZE present: runtime call.
func.func @transfer_size(%source: !fir.ref<!fir.array<4xf32>>, %mold: !fir.ref<i32>, %size: i32, %lhs: !fir.box<!fir.array<?xi32>>) {
  %0 = hlfir.transfer %source, %mold size %size : (!fir.ref<!fir.array<4xf32>>, !fir.ref<i32>, i32) -> !hlfir.expr<?xi32>
  hlfir.assign %0 to %lhs : !hlfir.expr<?xi32>, !fir.box<!fir.array<?xi32>>
  hlfir.destroy %0 : !hlfir.expr<?xi32>
  return
}
// CHECK-LABEL: func.func @transfer_size(
// CHECK-SAME:    %[[SIZE:[^:]*]]: i32,
// CHECK:         %[[SIZE64:.*]] = fir.convert %[[SIZE]] : (i32) -> i64
// CHECK:         fir.call @_FortranATransferSize(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[SIZE64]])
// CHECK:         hlfir.as_expr %{{.*}} move %{{.*}} : (!fir.box<!fir.array<?xi32>>, i1) -> !hlfir.expr<?xi32>
