// RUN: fir-opt %s --pass-pipeline="builtin.module(func.func(acc-fir-map-info-prep))" | FileCheck %s

// CHECK-LABEL: func.func @static_array
// CHECK: %[[C40:.*]] = arith.constant 40 : index
// CHECK: %[[P:.*]] = acc.alloc f32 count(%[[C40]] : index) async() -> !llvm.ptr
// CHECK: return %[[P]]
func.func @static_array() -> !llvm.ptr {
  %p = acc.alloc !fir.array<10x4xf32> async() -> !llvm.ptr
  return %p : !llvm.ptr
}

// CHECK-LABEL: func.func @dynamic_array
// CHECK-SAME: (%[[N:.*]]: index)
// CHECK: %[[P:.*]] = acc.alloc f32 count(%[[N]] : index) async() -> !llvm.ptr
// CHECK: return %[[P]]
func.func @dynamic_array(%n: index) -> !llvm.ptr {
  %p = acc.alloc !fir.array<?xf32> count(%n : index) async() -> !llvm.ptr
  return %p : !llvm.ptr
}

// CHECK-LABEL: func.func @partly_static_leading_dynamic
// CHECK-SAME: (%[[N:.*]]: index)
// CHECK: %[[C10:.*]] = arith.constant 10 : index
// CHECK: %[[P:.*]] = acc.alloc f32 count(%[[N]], %[[C10]] : index, index) async() -> !llvm.ptr
// CHECK: return %[[P]]
func.func @partly_static_leading_dynamic(%n: index) -> !llvm.ptr {
  %p = acc.alloc !fir.array<?x10xf32> count(%n : index) async() -> !llvm.ptr
  return %p : !llvm.ptr
}

// CHECK-LABEL: func.func @partly_static_trailing_dynamic
// CHECK-SAME: (%[[N:.*]]: index)
// CHECK: %[[C10:.*]] = arith.constant 10 : index
// CHECK: %[[P:.*]] = acc.alloc f32 count(%[[N]], %[[C10]] : index, index) async() -> !llvm.ptr
// CHECK: return %[[P]]
func.func @partly_static_trailing_dynamic(%n: index) -> !llvm.ptr {
  %p = acc.alloc !fir.array<10x?xf32> count(%n : index) async() -> !llvm.ptr
  return %p : !llvm.ptr
}

// CHECK-LABEL: func.func @static_char
// CHECK: %[[C8:.*]] = arith.constant 8 : index
// CHECK: %[[P:.*]] = acc.alloc !fir.char<1> count(%[[C8]] : index) async() -> !llvm.ptr
// CHECK: return %[[P]]
func.func @static_char() -> !llvm.ptr {
  %p = acc.alloc !fir.char<1, 8> async() -> !llvm.ptr
  return %p : !llvm.ptr
}

// CHECK-LABEL: func.func @dynamic_char
// CHECK-SAME: (%[[LEN:.*]]: index)
// CHECK: %[[P:.*]] = acc.alloc !fir.char<1> count(%[[LEN]] : index) async() -> !llvm.ptr
// CHECK: return %[[P]]
func.func @dynamic_char(%len: index) -> !llvm.ptr {
  %p = acc.alloc !fir.char<1, ?> count(%len : index) async() -> !llvm.ptr
  return %p : !llvm.ptr
}

// CHECK-LABEL: func.func @dynamic_array_of_dynamic_char
// CHECK-SAME: (%[[LEN:.*]]: index, %[[N:.*]]: index)
// CHECK: %[[C10:.*]] = arith.constant 10 : index
// CHECK: %[[P:.*]] = acc.alloc !fir.char<2> count(%[[LEN]], %[[N]], %[[C10]] : index, index, index) async() -> !llvm.ptr
// CHECK: return %[[P]]
func.func @dynamic_array_of_dynamic_char(%len: index, %n: index) -> !llvm.ptr {
  %p = acc.alloc !fir.array<?x10x!fir.char<2, ?>> count(%len, %n : index, index) async() -> !llvm.ptr
  return %p : !llvm.ptr
}

// CHECK-LABEL: func.func @static_array_of_static_char
// CHECK: %[[C20:.*]] = arith.constant 20 : index
// CHECK: %[[P:.*]] = acc.alloc !fir.char<1> count(%[[C20]] : index) async() -> !llvm.ptr
// CHECK: return %[[P]]
func.func @static_array_of_static_char() -> !llvm.ptr {
  %p = acc.alloc !fir.array<4x!fir.char<1, 5>> async() -> !llvm.ptr
  return %p : !llvm.ptr
}

// CHECK-LABEL: func.func @preserves_async
// CHECK-SAME: (%[[N:.*]]: index, %[[Q:.*]]: i64)
// CHECK: acc.alloc f32 count(%[[N]] : index) async(%[[Q]] : i64) -> !llvm.ptr
// CHECK: acc.alloc f32 count(%[[N]] : index) async() <asyncOnly> -> !llvm.ptr
func.func @preserves_async(%n: index, %q: i64) {
  %p1 = acc.alloc !fir.array<?xf32> count(%n : index) async(%q : i64) -> !llvm.ptr
  %p2 = acc.alloc !fir.array<?xf32> count(%n : index) async() <asyncOnly> -> !llvm.ptr
  return
}

// Descriptors are not rewritten: their size comes from the descriptor struct
// during lowering, so the type must reach the lowering unchanged.
// CHECK-LABEL: func.func @box_scalar_unchanged
// CHECK: acc.alloc !fir.box<!fir.heap<f32>> async() -> !llvm.ptr
func.func @box_scalar_unchanged() -> !llvm.ptr {
  %p = acc.alloc !fir.box<!fir.heap<f32>> async() -> !llvm.ptr
  return %p : !llvm.ptr
}

// CHECK-LABEL: func.func @box_array_unchanged
// CHECK: acc.alloc !fir.box<!fir.array<?xf32>> async() -> !llvm.ptr
func.func @box_array_unchanged() -> !llvm.ptr {
  %p = acc.alloc !fir.box<!fir.array<?xf32>> async() -> !llvm.ptr
  return %p : !llvm.ptr
}
