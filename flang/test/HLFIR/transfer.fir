// Test hlfir.transfer operation parse, verify (no errors), and unparse
// RUN: fir-opt %s | fir-opt | FileCheck %s

// Scalar SOURCE and scalar character MOLD.
func.func @transfer_scalar_char(%source: !fir.ref<i64>, %mold: !fir.ref<!fir.char<1,8>>) -> !hlfir.expr<!fir.char<1,8>> {
  %0 = hlfir.transfer %source, %mold : (!fir.ref<i64>, !fir.ref<!fir.char<1,8>>) -> !hlfir.expr<!fir.char<1,8>>
  return %0 : !hlfir.expr<!fir.char<1,8>>
}
// CHECK-LABEL:   func.func @transfer_scalar_char(
// CHECK-SAME:      %[[SOURCE:.*]]: !fir.ref<i64>, %[[MOLD:.*]]: !fir.ref<!fir.char<1,8>>)
// CHECK:           %[[RES:.*]] = hlfir.transfer %[[SOURCE]], %[[MOLD]] : (!fir.ref<i64>, !fir.ref<!fir.char<1,8>>) -> !hlfir.expr<!fir.char<1,8>>
// CHECK:           return %[[RES]]

// Trivial scalar result and MOLD value.
func.func @transfer_scalar_trivial(%source: !fir.ref<!fir.char<1,8>>, %mold: i64) -> i64 {
  %0 = hlfir.transfer %source, %mold : (!fir.ref<!fir.char<1,8>>, i64) -> i64
  return %0 : i64
}
// CHECK-LABEL:   func.func @transfer_scalar_trivial(
// CHECK-SAME:      %[[SOURCE:.*]]: !fir.ref<!fir.char<1,8>>, %[[MOLD:.*]]: i64)
// CHECK:           %[[RES:.*]] = hlfir.transfer %[[SOURCE]], %[[MOLD]] : (!fir.ref<!fir.char<1,8>>, i64) -> i64

// Array MOLD.
func.func @transfer_array_mold(%source: !fir.box<!fir.array<?x!fir.char<1,8>>>, %mold: !fir.ref<!fir.array<10xi64>>) -> !hlfir.expr<?xi64> {
  %0 = hlfir.transfer %source, %mold : (!fir.box<!fir.array<?x!fir.char<1,8>>>, !fir.ref<!fir.array<10xi64>>) -> !hlfir.expr<?xi64>
  return %0 : !hlfir.expr<?xi64>
}
// CHECK-LABEL:   func.func @transfer_array_mold(
// CHECK:           hlfir.transfer %{{.*}}, %{{.*}} : (!fir.box<!fir.array<?x!fir.char<1,8>>>, !fir.ref<!fir.array<10xi64>>) -> !hlfir.expr<?xi64>

// Scalar MOLD and SIZE.
func.func @transfer_size(%source: !hlfir.expr<?xf32>, %mold: !fir.boxchar<1>, %size: i64) -> !hlfir.expr<?x!fir.char<1,?>> {
  %0 = hlfir.transfer %source, %mold size %size : (!hlfir.expr<?xf32>, !fir.boxchar<1>, i64) -> !hlfir.expr<?x!fir.char<1,?>>
  return %0 : !hlfir.expr<?x!fir.char<1,?>>
}
// CHECK-LABEL:   func.func @transfer_size(
// CHECK:           hlfir.transfer %{{.*}}, %{{.*}} size %{{.*}} : (!hlfir.expr<?xf32>, !fir.boxchar<1>, i64) -> !hlfir.expr<?x!fir.char<1,?>>

// Derived type result.
func.func @transfer_derived(%source: !fir.ref<!fir.array<2xi32>>, %mold: !fir.ref<!fir.type<t{a:i32,b:i32}>>) -> !hlfir.expr<!fir.type<t{a:i32,b:i32}>> {
  %0 = hlfir.transfer %source, %mold : (!fir.ref<!fir.array<2xi32>>, !fir.ref<!fir.type<t{a:i32,b:i32}>>) -> !hlfir.expr<!fir.type<t{a:i32,b:i32}>>
  return %0 : !hlfir.expr<!fir.type<t{a:i32,b:i32}>>
}
// CHECK-LABEL:   func.func @transfer_derived(
// CHECK:           hlfir.transfer %{{.*}}, %{{.*}} : (!fir.ref<!fir.array<2xi32>>, !fir.ref<!fir.type<t{a:i32,b:i32}>>) -> !hlfir.expr<!fir.type<t{a:i32,b:i32}>>

// Polymorphic MOLD.
func.func @transfer_polymorphic(%source: !fir.ref<i64>, %mold: !fir.class<!fir.type<t{a:i32,b:i32}>>) -> !hlfir.expr<!fir.type<t{a:i32,b:i32}>?> {
  %0 = hlfir.transfer %source, %mold : (!fir.ref<i64>, !fir.class<!fir.type<t{a:i32,b:i32}>>) -> !hlfir.expr<!fir.type<t{a:i32,b:i32}>?>
  return %0 : !hlfir.expr<!fir.type<t{a:i32,b:i32}>?>
}
// CHECK-LABEL:   func.func @transfer_polymorphic(
// CHECK:           hlfir.transfer %{{.*}}, %{{.*}} : (!fir.ref<i64>, !fir.class<!fir.type<t{a:i32,b:i32}>>) -> !hlfir.expr<!fir.type<t{a:i32,b:i32}>?>
