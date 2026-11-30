// RUN: mlir-opt %s -finalize-memref-to-llvm | FileCheck %s
// RUN: mlir-opt %s -convert-to-llvm="filter-dialects=memref allow-pattern-rollback=0" | FileCheck %s

// memref.cast and memref.reshape are left unconverted, with nothing created,
// when a type involving an unranked memref cannot be converted.

// CHECK-LABEL: @cast_unranked_to_ranked
// CHECK-NEXT: memref.cast
// CHECK-NEXT: return
func.func @cast_unranked_to_ranked(%arg0: memref<*xf32, #spirv.storage_class<StorageBuffer>>) {
  %0 = memref.cast %arg0 : memref<*xf32, #spirv.storage_class<StorageBuffer>> to memref<?xf32, #spirv.storage_class<StorageBuffer>>
  return
}

// CHECK-LABEL: @cast_unranked_to_non_strided
// CHECK-NEXT: memref.cast
// CHECK-NEXT: return
func.func @cast_unranked_to_non_strided(%arg0: memref<*xf32>) {
  %0 = memref.cast %arg0 : memref<*xf32> to memref<?xf32, affine_map<(d0) -> (d0 mod 2)>>
  return
}

// CHECK-LABEL: @reshape_unranked_source_static_shape
// CHECK-NEXT: memref.reshape
// CHECK-NEXT: return
func.func @reshape_unranked_source_static_shape(%arg0: memref<*xf32, #spirv.storage_class<StorageBuffer>>, %shape: memref<1xindex>) {
  %0 = memref.reshape %arg0(%shape) : (memref<*xf32, #spirv.storage_class<StorageBuffer>>, memref<1xindex>) -> memref<?xf32>
  return
}

// CHECK-LABEL: @reshape_unranked_source_dynamic_shape
// CHECK-NEXT: memref.reshape
// CHECK-NEXT: return
func.func @reshape_unranked_source_dynamic_shape(%arg0: memref<*xf32, #spirv.storage_class<StorageBuffer>>, %shape: memref<?xindex>) {
  %0 = memref.reshape %arg0(%shape) : (memref<*xf32, #spirv.storage_class<StorageBuffer>>, memref<?xindex>) -> memref<*xf32>
  return
}

// CHECK-LABEL: @reshape_unranked_result
// CHECK-NEXT: memref.reshape
// CHECK-NEXT: return
func.func @reshape_unranked_result(%arg0: memref<4xf32>, %shape: memref<?xindex>) {
  %0 = memref.reshape %arg0(%shape) : (memref<4xf32>, memref<?xindex>) -> memref<*xf32, #spirv.storage_class<StorageBuffer>>
  return
}
