// RUN: fir-opt --canonicalize %s | FileCheck %s

// No folding for !fir.box<none>.
func.func @test_none(%arg0: !fir.box<none>) -> i1 {
  %0 = fir.is_contiguous_box %arg0 whole : (!fir.box<none>) -> i1
  return %0 : i1
}
// CHECK-LABEL:   func.func @test_none(
// CHECK-SAME:                         %[[VAL_0:[0-9]+|[a-zA-Z$._-][a-zA-Z0-9$._-]*]]: !fir.box<none>) -> i1 {
// CHECK:           %[[VAL_1:.*]] = fir.is_contiguous_box %[[VAL_0]] whole : (!fir.box<none>) -> i1
// CHECK:           return %[[VAL_1]] : i1
// CHECK:         }

// No folding for assumed rank arrays.
func.func @test_assumed_rank(%arg0: !fir.box<!fir.array<*:f32>>) -> i1 {
  %0 = fir.is_contiguous_box %arg0 innermost : (!fir.box<!fir.array<*:f32>>) -> i1
  return %0 : i1
}
// CHECK-LABEL:   func.func @test_assumed_rank(
// CHECK-SAME:                                 %[[VAL_0:[0-9]+|[a-zA-Z$._-][a-zA-Z0-9$._-]*]]: !fir.box<!fir.array<*:f32>>) -> i1 {
// CHECK:           %[[VAL_1:.*]] = fir.is_contiguous_box %[[VAL_0]] innermost : (!fir.box<!fir.array<*:f32>>) -> i1
// CHECK:           return %[[VAL_1]] : i1
// CHECK:         }

// Scalars are always contiguous.
func.func @test_scalar(%arg0: !fir.class<!fir.type<sometype{i:i32}>>) -> i1 {
  %0 = fir.is_contiguous_box %arg0 whole : (!fir.class<!fir.type<sometype{i:i32}>>) -> i1
  return %0 : i1
}
// CHECK-LABEL:   func.func @test_scalar(
// CHECK-SAME:                           %[[VAL_0:[0-9]+|[a-zA-Z$._-][a-zA-Z0-9$._-]*]]: !fir.class<!fir.type<sometype{i:i32}>>) -> i1 {
// CHECK:           %[[VAL_1:.*]] = arith.constant true
// CHECK:           return %[[VAL_1]] : i1
// CHECK:         }

// A static array boxed without a slice is contiguous.
func.func @test_embox_static(%arg0: !fir.ref<!fir.array<4xf32>>) -> i1 {
  %box = fir.embox %arg0 : (!fir.ref<!fir.array<4xf32>>) -> !fir.box<!fir.array<4xf32>>
  %contiguous = fir.is_contiguous_box %box whole : (!fir.box<!fir.array<4xf32>>) -> i1
  return %contiguous : i1
}
// CHECK-LABEL: func.func @test_embox_static(
// CHECK-NEXT: %[[TRUE:.*]] = arith.constant true
// CHECK-NEXT: return %[[TRUE]] : i1

// Dynamic extents and non-default lower bounds do not change contiguity.
func.func @test_embox_dynamic(%arg0: !fir.ref<!fir.array<?x?xf32>>, %lb0: index, %extent0: index, %lb1: index, %extent1: index) -> (i1, i1) {
  %shape = fir.shape_shift %lb0, %extent0, %lb1, %extent1 : (index, index, index, index) -> !fir.shapeshift<2>
  %box = fir.embox %arg0(%shape) : (!fir.ref<!fir.array<?x?xf32>>, !fir.shapeshift<2>) -> !fir.box<!fir.array<?x?xf32>>
  %whole = fir.is_contiguous_box %box whole : (!fir.box<!fir.array<?x?xf32>>) -> i1
  %innermost = fir.is_contiguous_box %box innermost : (!fir.box<!fir.array<?x?xf32>>) -> i1
  return %whole, %innermost : i1, i1
}
// CHECK-LABEL: func.func @test_embox_dynamic(
// CHECK-NEXT: %[[TRUE:.*]] = arith.constant true
// CHECK-NEXT: return %[[TRUE]], %[[TRUE]] : i1, i1

// An empty array boxed without a slice is also contiguous.
func.func @test_embox_empty(%arg0: !fir.ref<!fir.array<0xf32>>) -> i1 {
  %box = fir.embox %arg0 : (!fir.ref<!fir.array<0xf32>>) -> !fir.box<!fir.array<0xf32>>
  %contiguous = fir.is_contiguous_box %box whole : (!fir.box<!fir.array<0xf32>>) -> i1
  return %contiguous : i1
}
// CHECK-LABEL: func.func @test_embox_empty(
// CHECK-NEXT: %[[TRUE:.*]] = arith.constant true
// CHECK-NEXT: return %[[TRUE]] : i1

// A slice can make the boxed array non-contiguous.
func.func @test_embox_slice(%arg0: !fir.ref<!fir.array<8xf32>>) -> (i1, i1) {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c8 = arith.constant 8 : index
  %shape = fir.shape %c8 : (index) -> !fir.shape<1>
  %slice = fir.slice %c1, %c8, %c2 : (index, index, index) -> !fir.slice<1>
  %box = fir.embox %arg0(%shape) [%slice] : (!fir.ref<!fir.array<8xf32>>, !fir.shape<1>, !fir.slice<1>) -> !fir.box<!fir.array<4xf32>>
  %whole = fir.is_contiguous_box %box whole : (!fir.box<!fir.array<4xf32>>) -> i1
  %innermost = fir.is_contiguous_box %box innermost : (!fir.box<!fir.array<4xf32>>) -> i1
  return %whole, %innermost : i1, i1
}
// CHECK-LABEL: func.func @test_embox_slice(
// CHECK: %[[BOX:.*]] = fir.embox
// CHECK: %[[WHOLE:.*]] = fir.is_contiguous_box %[[BOX]] whole
// CHECK-NEXT: %[[INNERMOST:.*]] = fir.is_contiguous_box %[[BOX]] innermost
// CHECK-NEXT: return %[[WHOLE]], %[[INNERMOST]] : i1, i1

// A static shape alone does not prove that an incoming descriptor is contiguous.
func.func @test_array_box(%arg0: !fir.box<!fir.array<4xf32>>) -> i1 {
  %contiguous = fir.is_contiguous_box %arg0 whole : (!fir.box<!fir.array<4xf32>>) -> i1
  return %contiguous : i1
}
// CHECK-LABEL: func.func @test_array_box(
// CHECK-NEXT: %[[CONTIGUOUS:.*]] = fir.is_contiguous_box %{{.*}} whole
// CHECK-NEXT: return %[[CONTIGUOUS]] : i1

// Taking only the first two rows from each column leaves a gap between columns.
func.func @test_embox_cropped_inner(%arg0: !fir.ref<!fir.array<4x4xf32>>) -> i1 {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %shape = fir.shape %c4, %c4 : (index, index) -> !fir.shape<2>
  %slice = fir.slice %c1, %c2, %c1, %c1, %c4, %c1 : (index, index, index, index, index, index) -> !fir.slice<2>
  %box = fir.embox %arg0(%shape) [%slice] : (!fir.ref<!fir.array<4x4xf32>>, !fir.shape<2>, !fir.slice<2>) -> !fir.box<!fir.array<2x4xf32>>
  %whole = fir.is_contiguous_box %box whole : (!fir.box<!fir.array<2x4xf32>>) -> i1
  return %whole : i1
}
// CHECK-LABEL: func.func @test_embox_cropped_inner(
// CHECK: %[[BOX:.*]] = fir.embox
// CHECK: %[[WHOLE:.*]] = fir.is_contiguous_box %[[BOX]] whole
// CHECK-NEXT: return %[[WHOLE]] : i1
