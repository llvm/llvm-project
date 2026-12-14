// RUN: mlir-opt %s -acc-to-llvm -split-input-file | FileCheck %s

// Scalar f32 allocation and free (4 bytes, sync async queue -1).
// CHECK-LABEL: llvm.func @test_alloc_free_f32
// CHECK: %[[SIZE:.*]] = llvm.mlir.constant(4 : i64) : i64
// CHECK: %[[DEV:.*]] = llvm.mlir.constant(0 : i64) : i64
// CHECK: %[[ASYNC:.*]] = llvm.mlir.constant(-1 : i64) : i64
// CHECK: %[[PTR:.*]] = llvm.call @__tgt_acc_alloc(%{{[^,]+}}, %[[DEV]], %[[SIZE]], %[[ASYNC]]) : (!llvm.ptr, i64, i64, i64) -> !llvm.ptr
// CHECK: llvm.call @__tgt_acc_free(%{{[^,]+}}, %{{[^,]+}}, %[[PTR]], %{{[^)]+}}) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
module {
  func.func @test_alloc_free_f32() {
    %p = acc.alloc f32 async() -> !llvm.ptr
    acc.free %p async() : !llvm.ptr
    return
  }
}

// -----

// Static memref allocation (10 * 4 = 40 bytes).
// CHECK-LABEL: llvm.func @test_alloc_static_memref
// CHECK: %[[SIZE:.*]] = llvm.mlir.constant(40 : i64) : i64
// CHECK: llvm.call @__tgt_acc_alloc(%{{[^,]+}}, %{{[^,]+}}, %[[SIZE]], %{{[^)]+}})
module {
  func.func @test_alloc_static_memref() -> !llvm.ptr {
    %p = acc.alloc memref<10xf32> async() -> !llvm.ptr
    return %p : !llvm.ptr
  }
}

// -----

// Each vector<3xf32> element has a 12-byte store size and 16-byte alignment,
// so its allocation stride is 16 bytes (4 * 16 = 64 bytes, not 4 * 12 = 48).
// CHECK-LABEL: llvm.func @test_alloc_padded_elem_memref
// CHECK: %[[SIZE:.*]] = llvm.mlir.constant(64 : i64) : i64
// CHECK: llvm.call @__tgt_acc_alloc(%{{[^,]+}}, %{{[^,]+}}, %[[SIZE]], %{{[^)]+}})
module {
  func.func @test_alloc_padded_elem_memref() -> !llvm.ptr {
    %p = acc.alloc memref<4xvector<3xf32>> async() -> !llvm.ptr
    return %p : !llvm.ptr
  }
}

// -----

// Dynamic memref allocation with count (4 * %n bytes).
// CHECK-LABEL: llvm.func @test_alloc_dynamic_memref
// CHECK-SAME: (%[[N:.*]]: i64)
// CHECK: %[[ELEM:.*]] = llvm.mlir.constant(4 : i64) : i64
// CHECK: %[[SIZE:.*]] = llvm.mul %[[ELEM]], %[[N]] : i64
// CHECK: llvm.call @__tgt_acc_alloc(%{{[^,]+}}, %{{[^,]+}}, %[[SIZE]], %{{[^)]+}})
module {
  func.func @test_alloc_dynamic_memref(%n: index) -> !llvm.ptr {
    %p = acc.alloc memref<?xf32> count(%n : index) async() -> !llvm.ptr
    return %p : !llvm.ptr
  }
}

// -----

// Partially static memref allocation (10 * 4 * %n = 40 * %n bytes).
// CHECK-LABEL: llvm.func @test_alloc_partly_static_memref
// CHECK-SAME: (%[[N:.*]]: i64)
// CHECK: %[[BASE:.*]] = llvm.mlir.constant(40 : i64) : i64
// CHECK: %[[SIZE:.*]] = llvm.mul %[[BASE]], %[[N]] : i64
// CHECK: llvm.call @__tgt_acc_alloc(%{{[^,]+}}, %{{[^,]+}}, %[[SIZE]], %{{[^)]+}})
module {
  func.func @test_alloc_partly_static_memref(%n: index) -> !llvm.ptr {
    %p = acc.alloc memref<10x?xf32> count(%n : index) async() -> !llvm.ptr
    return %p : !llvm.ptr
  }
}

// -----

// Scalar type with multiple count operands (4 * %n * %m bytes).
// CHECK-LABEL: llvm.func @test_alloc_scalar_counts
// CHECK-SAME: (%[[N:.*]]: i64, %[[M:.*]]: i32)
// CHECK: %[[ELEM:.*]] = llvm.mlir.constant(4 : i64) : i64
// CHECK: %[[S1:.*]] = llvm.mul %[[ELEM]], %[[N]] : i64
// CHECK: %[[M64:.*]] = llvm.sext %[[M]] : i32 to i64
// CHECK: %[[SIZE:.*]] = llvm.mul %[[S1]], %[[M64]] : i64
// CHECK: llvm.call @__tgt_acc_alloc(%{{[^,]+}}, %{{[^,]+}}, %[[SIZE]], %{{[^)]+}})
module {
  func.func @test_alloc_scalar_counts(%n: i64, %m: i32) -> !llvm.ptr {
    %p = acc.alloc f32 count(%n, %m : i64, i32) async() -> !llvm.ptr
    return %p : !llvm.ptr
  }
}

// -----

// Explicit byte-size allocation (narrow integer sign-extended to i64).
// CHECK-LABEL: llvm.func @test_alloc_byte_size
// CHECK-SAME: (%[[BYTES:.*]]: i32)
// CHECK: %[[SIZE:.*]] = llvm.sext %[[BYTES]] : i32 to i64
// CHECK: llvm.call @__tgt_acc_alloc(%{{[^,]+}}, %{{[^,]+}}, %[[SIZE]], %{{[^)]+}})
module {
  func.func @test_alloc_byte_size(%bytes: i32) -> !llvm.ptr {
    %p = acc.alloc i8 count(%bytes : i32) async() -> !llvm.ptr
    return %p : !llvm.ptr
  }
}

// -----

// Explicit async queue and asyncOnly on alloc and free.
// CHECK-LABEL: llvm.func @test_alloc_free_async
// CHECK-SAME: (%[[QUEUE:.*]]: i64)
// CHECK: %[[P1:.*]] = llvm.call @__tgt_acc_alloc(%{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %[[QUEUE]])
// CHECK: llvm.call @__tgt_acc_free(%{{[^,]+}}, %{{[^,]+}}, %[[P1]], %[[QUEUE]])
// CHECK: %[[DEFAULT_ASYNC:.*]] = llvm.mlir.constant(-4 : i64) : i64
// CHECK: %[[P2:.*]] = llvm.call @__tgt_acc_alloc(%{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %[[DEFAULT_ASYNC]])
// CHECK: %[[DEFAULT_ASYNC2:.*]] = llvm.mlir.constant(-4 : i64) : i64
// CHECK: llvm.call @__tgt_acc_free(%{{[^,]+}}, %{{[^,]+}}, %[[P2]], %[[DEFAULT_ASYNC2]])
module {
  func.func @test_alloc_free_async(%q: i64) {
    %p1 = acc.alloc f32 async(%q : i64) -> !llvm.ptr
    acc.free %p1 async(%q : i64) : !llvm.ptr
    %p2 = acc.alloc f32 async() <asyncOnly> -> !llvm.ptr
    acc.free %p2 async() <asyncOnly> : !llvm.ptr
    return
  }
}
