// RUN: fir-opt %s --pass-pipeline="builtin.module(acc-initialize-fir-analyses,func.func(acc-fir-map-info-prep),acc-to-llvm)" -split-input-file | FileCheck %s

// Scalar heap descriptor: 24-byte header only.
// CHECK-LABEL: llvm.func @box_scalar
// CHECK: %[[SIZE:.*]] = llvm.mlir.constant(24 : i64) : i64
// CHECK: llvm.call @__tgt_acc_alloc(%{{[^,]+}}, %{{[^,]+}}, %[[SIZE]],
module attributes {dlti.dl_spec = #dlti.dl_spec<>} {
  func.func @box_scalar() -> !llvm.ptr {
    %p = acc.alloc !fir.box<!fir.heap<f32>> async() -> !llvm.ptr
    return %p : !llvm.ptr
  }
}

// -----

// Rank-1 array descriptor: 24-byte header + 1 * 24-byte CFI_dim_t = 48 bytes.
// CHECK-LABEL: llvm.func @box_rank1
// CHECK: %[[SIZE:.*]] = llvm.mlir.constant(48 : i64) : i64
// CHECK: llvm.call @__tgt_acc_alloc(%{{[^,]+}}, %{{[^,]+}}, %[[SIZE]],
module attributes {dlti.dl_spec = #dlti.dl_spec<>} {
  func.func @box_rank1() -> !llvm.ptr {
    %p = acc.alloc !fir.box<!fir.array<?xf32>> async() -> !llvm.ptr
    return %p : !llvm.ptr
  }
}

// -----

// Rank-2 array descriptor: 24-byte header + 2 * 24-byte CFI_dim_t = 72 bytes.
// CHECK-LABEL: llvm.func @box_rank2
// CHECK: %[[SIZE:.*]] = llvm.mlir.constant(72 : i64) : i64
// CHECK: llvm.call @__tgt_acc_alloc(%{{[^,]+}}, %{{[^,]+}}, %[[SIZE]],
module attributes {dlti.dl_spec = #dlti.dl_spec<>} {
  func.func @box_rank2() -> !llvm.ptr {
    %p = acc.alloc !fir.box<!fir.heap<!fir.array<?x?xf64>>> async() -> !llvm.ptr
    return %p : !llvm.ptr
  }
}

// -----

// Partially static FIR array with leading dynamic dim: 4 * %n * 10 bytes.
// CHECK-LABEL: llvm.func @partly_static_array
// CHECK-SAME: (%[[N:.*]]: i64)
// CHECK: %[[C10:.*]] = llvm.mlir.constant(10 : i64) : i64
// CHECK: %[[ELEM:.*]] = llvm.mlir.constant(4 : i64) : i64
// CHECK: %[[S1:.*]] = llvm.mul %[[ELEM]], %[[N]] : i64
// CHECK: %[[SIZE:.*]] = llvm.mul %[[S1]], %[[C10]] : i64
// CHECK: llvm.call @__tgt_acc_alloc(%{{[^,]+}}, %{{[^,]+}}, %[[SIZE]],
module attributes {dlti.dl_spec = #dlti.dl_spec<>} {
  func.func @partly_static_array(%n: index) -> !llvm.ptr {
    %p = acc.alloc !fir.array<?x10xf32> count(%n : index) async() -> !llvm.ptr
    return %p : !llvm.ptr
  }
}

// -----

// Dynamic-length kind-2 character: 2 * %len bytes.
// CHECK-LABEL: llvm.func @dynamic_char_kind2
// CHECK-SAME: (%[[LEN:.*]]: i64)
// CHECK: %[[ELEM:.*]] = llvm.mlir.constant(2 : i64) : i64
// CHECK: %[[SIZE:.*]] = llvm.mul %[[ELEM]], %[[LEN]] : i64
// CHECK: llvm.call @__tgt_acc_alloc(%{{[^,]+}}, %{{[^,]+}}, %[[SIZE]],
module attributes {dlti.dl_spec = #dlti.dl_spec<>} {
  func.func @dynamic_char_kind2(%len: index) -> !llvm.ptr {
    %p = acc.alloc !fir.char<2, ?> count(%len : index) async() -> !llvm.ptr
    return %p : !llvm.ptr
  }
}

// -----

// FIR pointer type: 8 bytes.
// CHECK-LABEL: llvm.func @fir_heap_ptr
// CHECK: %[[SIZE:.*]] = llvm.mlir.constant(8 : i64) : i64
// CHECK: llvm.call @__tgt_acc_alloc(%{{[^,]+}}, %{{[^,]+}}, %[[SIZE]],
module attributes {dlti.dl_spec = #dlti.dl_spec<>} {
  func.func @fir_heap_ptr() -> !llvm.ptr {
    %p = acc.alloc !fir.heap<!fir.array<?xf32>> async() -> !llvm.ptr
    return %p : !llvm.ptr
  }
}

// -----

// Polymorphic scalar descriptor: 24-byte header + 16-byte extended fields = 40 bytes.
// CHECK-LABEL: llvm.func @class_scalar
// CHECK: %[[SIZE:.*]] = llvm.mlir.constant(40 : i64) : i64
// CHECK: llvm.call @__tgt_acc_alloc(%{{[^,]+}}, %{{[^,]+}}, %[[SIZE]],
module attributes {dlti.dl_spec = #dlti.dl_spec<>} {
  func.func @class_scalar() -> !llvm.ptr {
    %p = acc.alloc !fir.class<none> async() -> !llvm.ptr
    return %p : !llvm.ptr
  }
}

// -----

// Polymorphic rank-1 array descriptor: 24-byte header + 24-byte dim + 16-byte extended fields = 64 bytes.
// CHECK-LABEL: llvm.func @class_rank1
// CHECK: %[[SIZE:.*]] = llvm.mlir.constant(64 : i64) : i64
// CHECK: llvm.call @__tgt_acc_alloc(%{{[^,]+}}, %{{[^,]+}}, %[[SIZE]],
module attributes {dlti.dl_spec = #dlti.dl_spec<>} {
  func.func @class_rank1() -> !llvm.ptr {
    %p = acc.alloc !fir.class<!fir.array<?xnone>> async() -> !llvm.ptr
    return %p : !llvm.ptr
  }
}

// -----

// Array of a derived type with trailing padding: f64 (8) + i8 (1) aligned to 8
// gives a 16-byte stride, so 3 elements = 48 bytes.
// CHECK-LABEL: llvm.func @padded_record_array
// CHECK: %[[C3:.*]] = llvm.mlir.constant(3 : i64) : i64
// CHECK: %[[C16:.*]] = llvm.mlir.constant(16 : i64) : i64
// CHECK: %[[SIZE:.*]] = llvm.mul %[[C16]], %[[C3]] : i64
// CHECK: llvm.call @__tgt_acc_alloc(%{{[^,]+}}, %{{[^,]+}}, %[[SIZE]],
module attributes {dlti.dl_spec = #dlti.dl_spec<>} {
  func.func @padded_record_array() -> !llvm.ptr {
    %p = acc.alloc !fir.array<3x!fir.type<paddedty{a:f64, b:i8}>> async() -> !llvm.ptr
    return %p : !llvm.ptr
  }
}
