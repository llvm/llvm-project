// Test hlfir.transfer simplification.
// RUN: fir-opt %s --simplify-hlfir-intrinsics | FileCheck %s --check-prefixes=ALL,NOSE
// RUN: fir-opt %s --simplify-hlfir-intrinsics=allow-new-side-effects=true | FileCheck %s --check-prefixes=ALL,SE

// Scalar character result: evaluated in memory.
func.func @test_scalar_char(%source: !fir.ref<i64>, %mold: !fir.ref<!fir.char<1,8>>) -> !hlfir.expr<!fir.char<1,8>> {
  %0 = hlfir.transfer %source, %mold : (!fir.ref<i64>, !fir.ref<!fir.char<1,8>>) -> !hlfir.expr<!fir.char<1,8>>
  return %0 : !hlfir.expr<!fir.char<1,8>>
}
// ALL-LABEL: func.func @test_scalar_char(
// ALL-SAME:    %[[SOURCE:.*]]: !fir.ref<i64>,
// NOSE:        hlfir.transfer
// SE:          %[[RES:.*]] = hlfir.eval_in_mem typeparams %{{.*}} : (index) -> !hlfir.expr<!fir.char<1,8>> {
// SE:          ^bb0(%[[MEM:.*]]: !fir.ref<!fir.char<1,8>>):
// SE:            %[[SB:.*]] = fir.convert %[[SOURCE]] : (!fir.ref<i64>) -> !fir.ref<!fir.array<8xi8>>
// SE:            %[[DB:.*]] = fir.convert %[[MEM]] : (!fir.ref<!fir.char<1,8>>) -> !fir.ref<!fir.array<8xi8>>
// SE:            fir.copy %[[SB]] to %[[DB]] no_overlap : !fir.ref<!fir.array<8xi8>>, !fir.ref<!fir.array<8xi8>>
// SE:          }
// SE:          return %[[RES]]

// Scalar character result longer than SOURCE: padded with zeros.
func.func @test_scalar_char_padded(%source: !fir.ref<i32>, %mold: !fir.ref<!fir.char<1,8>>) -> !hlfir.expr<!fir.char<1,8>> {
  %0 = hlfir.transfer %source, %mold : (!fir.ref<i32>, !fir.ref<!fir.char<1,8>>) -> !hlfir.expr<!fir.char<1,8>>
  return %0 : !hlfir.expr<!fir.char<1,8>>
}
// ALL-LABEL: func.func @test_scalar_char_padded(
// ALL-SAME:    %[[SOURCE:.*]]: !fir.ref<i32>,
// NOSE:        hlfir.transfer
// SE:          hlfir.eval_in_mem typeparams %{{.*}} : (index) -> !hlfir.expr<!fir.char<1,8>> {
// SE:          ^bb0(%[[MEM:.*]]: !fir.ref<!fir.char<1,8>>):
// SE:            %[[DB8:.*]] = fir.convert %[[MEM]] : (!fir.ref<!fir.char<1,8>>) -> !fir.ref<!fir.array<8xi8>>
// SE:            %[[TAIL:.*]] = fir.coordinate_of %[[DB8]], %c4 : (!fir.ref<!fir.array<8xi8>>, index) -> !fir.ref<i8>
// SE:            %[[TAILPTR:.*]] = fir.convert %[[TAIL]] : (!fir.ref<i8>) -> !llvm.ptr
// SE:            "llvm.intr.memset"(%[[TAILPTR]], %c0_i8, %c4_i64) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
// SE:            %[[SB:.*]] = fir.convert %[[SOURCE]] : (!fir.ref<i32>) -> !fir.ref<!fir.array<4xi8>>
// SE:            %[[DB:.*]] = fir.convert %[[MEM]] : (!fir.ref<!fir.char<1,8>>) -> !fir.ref<!fir.array<4xi8>>
// SE:            fir.copy %[[SB]] to %[[DB]] no_overlap : !fir.ref<!fir.array<4xi8>>, !fir.ref<!fir.array<4xi8>>

// Big scalar character result: only the tail is zeroed, with a memset.
func.func @test_scalar_char_big(%source: !fir.ref<i64>, %mold: !fir.ref<!fir.char<1,1000000>>) -> !hlfir.expr<!fir.char<1,1000000>> {
  %0 = hlfir.transfer %source, %mold : (!fir.ref<i64>, !fir.ref<!fir.char<1,1000000>>) -> !hlfir.expr<!fir.char<1,1000000>>
  return %0 : !hlfir.expr<!fir.char<1,1000000>>
}
// ALL-LABEL: func.func @test_scalar_char_big(
// ALL-SAME:    %[[SOURCE:.*]]: !fir.ref<i64>,
// NOSE:        hlfir.transfer
// SE:          hlfir.eval_in_mem typeparams %{{.*}} : (index) -> !hlfir.expr<!fir.char<1,1000000>> {
// SE:          ^bb0(%[[MEM:.*]]: !fir.ref<!fir.char<1,1000000>>):
// SE:            %[[DBALL:.*]] = fir.convert %[[MEM]] : (!fir.ref<!fir.char<1,1000000>>) -> !fir.ref<!fir.array<1000000xi8>>
// SE:            %[[TAIL:.*]] = fir.coordinate_of %[[DBALL]], %c8 : (!fir.ref<!fir.array<1000000xi8>>, index) -> !fir.ref<i8>
// SE:            %[[TAILPTR:.*]] = fir.convert %[[TAIL]] : (!fir.ref<i8>) -> !llvm.ptr
// SE:            "llvm.intr.memset"(%[[TAILPTR]], %c0_i8, %c999992_i64) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
// SE:            %[[SB:.*]] = fir.convert %[[SOURCE]] : (!fir.ref<i64>) -> !fir.ref<!fir.array<8xi8>>
// SE:            %[[DB:.*]] = fir.convert %[[MEM]] : (!fir.ref<!fir.char<1,1000000>>) -> !fir.ref<!fir.array<8xi8>>
// SE:            fir.copy %[[SB]] to %[[DB]] no_overlap : !fir.ref<!fir.array<8xi8>>, !fir.ref<!fir.array<8xi8>>

// Trivial result that is not loaded directly from SOURCE storage even if the
// SOURCE type is aligned enough: storage association can make SOURCE storage
// less aligned than its type.
func.func @test_scalar_trivial_aligned(%source: !fir.ref<f64>) -> i64 {
  %mold = arith.constant 0 : i64
  %0 = hlfir.transfer %source, %mold : (!fir.ref<f64>, i64) -> i64
  return %0 : i64
}
// ALL-LABEL: func.func @test_scalar_trivial_aligned(
// ALL-SAME:    %[[SOURCE:.*]]: !fir.ref<f64>) -> i64 {
// NOSE:        hlfir.transfer
// SE:          %[[TMP:.*]] = fir.alloca i64
// SE:          %[[SB:.*]] = fir.convert %[[SOURCE]] : (!fir.ref<f64>) -> !fir.ref<!fir.array<8xi8>>
// SE:          %[[DB:.*]] = fir.convert %[[TMP]] : (!fir.ref<i64>) -> !fir.ref<!fir.array<8xi8>>
// SE:          fir.copy %[[SB]] to %[[DB]] no_overlap : !fir.ref<!fir.array<8xi8>>, !fir.ref<!fir.array<8xi8>>
// SE:          %[[RES:.*]] = fir.load %[[TMP]] : !fir.ref<i64>
// SE:          return %[[RES]] : i64

// Trivial result without alignment requirement loaded directly from SOURCE
// storage.
func.func @test_scalar_trivial_byte(%source: !fir.ref<f64>) -> i8 {
  %mold = arith.constant 0 : i8
  %0 = hlfir.transfer %source, %mold : (!fir.ref<f64>, i8) -> i8
  return %0 : i8
}
// ALL-LABEL: func.func @test_scalar_trivial_byte(
// ALL-SAME:    %[[SOURCE:.*]]: !fir.ref<f64>) -> i8 {
// ALL:         %[[CAST:.*]] = fir.convert %[[SOURCE]] : (!fir.ref<f64>) -> !fir.ref<i8>
// ALL:         %[[RES:.*]] = fir.load %[[CAST]] : !fir.ref<i8>
// ALL:         return %[[RES]] : i8

// Trivial result that cannot be loaded from SOURCE storage because
// it may not be aligned.
func.func @test_scalar_trivial_unaligned(%source: !fir.ref<!fir.char<1,8>>) -> i64 {
  %mold = arith.constant 0 : i64
  %0 = hlfir.transfer %source, %mold : (!fir.ref<!fir.char<1,8>>, i64) -> i64
  return %0 : i64
}
// ALL-LABEL: func.func @test_scalar_trivial_unaligned(
// ALL-SAME:    %[[SOURCE:.*]]: !fir.ref<!fir.char<1,8>>) -> i64 {
// NOSE:        hlfir.transfer
// SE:          %[[TMP:.*]] = fir.alloca i64
// SE:          %[[SB:.*]] = fir.convert %[[SOURCE]] : (!fir.ref<!fir.char<1,8>>) -> !fir.ref<!fir.array<8xi8>>
// SE:          %[[DB:.*]] = fir.convert %[[TMP]] : (!fir.ref<i64>) -> !fir.ref<!fir.array<8xi8>>
// SE:          fir.copy %[[SB]] to %[[DB]] no_overlap : !fir.ref<!fir.array<8xi8>>, !fir.ref<!fir.array<8xi8>>
// SE:          %[[RES:.*]] = fir.load %[[TMP]] : !fir.ref<i64>
// SE:          return %[[RES]] : i64

// Trivial result longer than SOURCE.
func.func @test_scalar_trivial_padded(%source: !fir.ref<i32>) -> i64 {
  %mold = arith.constant 0 : i64
  %0 = hlfir.transfer %source, %mold : (!fir.ref<i32>, i64) -> i64
  return %0 : i64
}
// ALL-LABEL: func.func @test_scalar_trivial_padded(
// ALL-SAME:    %[[SOURCE:.*]]: !fir.ref<i32>) -> i64 {
// NOSE:        hlfir.transfer
// SE:          %[[TMP:.*]] = fir.alloca i64
// SE:          %[[DB8:.*]] = fir.convert %[[TMP]] : (!fir.ref<i64>) -> !fir.ref<!fir.array<8xi8>>
// SE:          %[[TAIL:.*]] = fir.coordinate_of %[[DB8]], %c4 : (!fir.ref<!fir.array<8xi8>>, index) -> !fir.ref<i8>
// SE:          %[[TAILPTR:.*]] = fir.convert %[[TAIL]] : (!fir.ref<i8>) -> !llvm.ptr
// SE:          "llvm.intr.memset"(%[[TAILPTR]], %c0_i8, %c4_i64) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
// SE:          %[[SB:.*]] = fir.convert %[[SOURCE]] : (!fir.ref<i32>) -> !fir.ref<!fir.array<4xi8>>
// SE:          %[[DB:.*]] = fir.convert %[[TMP]] : (!fir.ref<i64>) -> !fir.ref<!fir.array<4xi8>>
// SE:          fir.copy %[[SB]] to %[[DB]] no_overlap : !fir.ref<!fir.array<4xi8>>, !fir.ref<!fir.array<4xi8>>
// SE:          %[[RES:.*]] = fir.load %[[TMP]] : !fir.ref<i64>
// SE:          return %[[RES]] : i64

// Trivial SOURCE value of the same size.
func.func @test_scalar_value(%source: f64) -> i64 {
  %mold = arith.constant 0 : i64
  %0 = hlfir.transfer %source, %mold : (f64, i64) -> i64
  return %0 : i64
}
// ALL-LABEL: func.func @test_scalar_value(
// ALL-SAME:    %[[SOURCE:.*]]: f64) -> i64 {
// ALL:         %[[RES:.*]] = arith.bitcast %[[SOURCE]] : f64 to i64
// ALL:         return %[[RES]] : i64

// Negative tests.

func.func @test_size(%source: !fir.ref<i64>, %mold: !fir.ref<i32>, %size: i32) -> !hlfir.expr<?xi32> {
  %0 = hlfir.transfer %source, %mold size %size : (!fir.ref<i64>, !fir.ref<i32>, i32) -> !hlfir.expr<?xi32>
  return %0 : !hlfir.expr<?xi32>
}
// ALL-LABEL: func.func @test_size(
// ALL:         hlfir.transfer

func.func @test_dynamic_size_source(%source: !fir.box<!fir.array<?xi64>>, %mold: !fir.ref<!fir.char<1,8>>) -> !hlfir.expr<!fir.char<1,8>> {
  %0 = hlfir.transfer %source, %mold : (!fir.box<!fir.array<?xi64>>, !fir.ref<!fir.char<1,8>>) -> !hlfir.expr<!fir.char<1,8>>
  return %0 : !hlfir.expr<!fir.char<1,8>>
}
// ALL-LABEL: func.func @test_dynamic_size_source(
// ALL:         hlfir.transfer

func.func @test_dynamic_length_result(%source: !fir.ref<i64>, %mold: !fir.boxchar<1>) -> !hlfir.expr<!fir.char<1,?>> {
  %0 = hlfir.transfer %source, %mold : (!fir.ref<i64>, !fir.boxchar<1>) -> !hlfir.expr<!fir.char<1,?>>
  return %0 : !hlfir.expr<!fir.char<1,?>>
}
// ALL-LABEL: func.func @test_dynamic_length_result(
// ALL:         hlfir.transfer

func.func @test_polymorphic_source(%source: !fir.class<!fir.type<t{i:i64}>>) -> i64 {
  %mold = arith.constant 0 : i64
  %0 = hlfir.transfer %source, %mold : (!fir.class<!fir.type<t{i:i64}>>, i64) -> i64
  return %0 : i64
}
// ALL-LABEL: func.func @test_polymorphic_source(
// ALL:         hlfir.transfer

func.func @test_descriptor_component(%source: !fir.ref<!fir.type<tptr{p:!fir.box<!fir.ptr<i32>>}>>, %mold: !fir.ref<!fir.char<1,24>>) -> !hlfir.expr<!fir.char<1,24>> {
  %0 = hlfir.transfer %source, %mold : (!fir.ref<!fir.type<tptr{p:!fir.box<!fir.ptr<i32>>}>>, !fir.ref<!fir.char<1,24>>) -> !hlfir.expr<!fir.char<1,24>>
  return %0 : !hlfir.expr<!fir.char<1,24>>
}
// ALL-LABEL: func.func @test_descriptor_component(
// ALL:         hlfir.transfer

func.func @test_polymorphic_mold(%source: !fir.ref<i64>, %mold: !fir.class<!fir.type<t{i:i64}>>) -> !hlfir.expr<!fir.type<t{i:i64}>?> {
  %0 = hlfir.transfer %source, %mold : (!fir.ref<i64>, !fir.class<!fir.type<t{i:i64}>>) -> !hlfir.expr<!fir.type<t{i:i64}>?>
  return %0 : !hlfir.expr<!fir.type<t{i:i64}>?>
}
// ALL-LABEL: func.func @test_polymorphic_mold(
// ALL:         hlfir.transfer
