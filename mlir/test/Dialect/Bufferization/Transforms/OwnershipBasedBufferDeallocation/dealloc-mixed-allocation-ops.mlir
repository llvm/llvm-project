// RUN: mlir-opt %s -buffer-deallocation-pipeline=allocation-op=memref.alloc \
// RUN:   | FileCheck %s --check-prefix=MEMREF
// RUN: mlir-opt %s -buffer-deallocation-pipeline=allocation-op=test.alloc_buffer \
// RUN:   | FileCheck %s --check-prefix=TEST

// Each run owns and deallocates only the buffers of its allocation operation.

// MEMREF-LABEL: func @mixed_allocation_ops
//  MEMREF-SAME: (%[[COND:.*]]: i1)
//       MEMREF: %[[RESULT:.*]] = scf.if %[[COND]]
//       MEMREF:   memref.alloc()
//       MEMREF: } else {
//       MEMREF:   test.alloc_buffer
//       MEMREF: %[[BASE:.*]], %{{.*}}, %{{.*}}, %{{.*}} = memref.extract_strided_metadata %[[RESULT]]
//  MEMREF-NEXT: scf.if %[[COND]] {
//  MEMREF-NEXT:   memref.dealloc %[[BASE]]
//  MEMREF-NEXT: }
//   MEMREF-NOT: test.dealloc_buffer

// TEST-LABEL: func @mixed_allocation_ops
//  TEST-SAME: (%[[COND:.*]]: i1)
//      TEST: %[[NOT_COND:.*]] = arith.xori %[[COND]], %true
//      TEST: %[[RESULT:.*]] = scf.if %[[COND]]
//      TEST:   memref.alloc()
//      TEST: } else {
//      TEST:   test.alloc_buffer
//      TEST: %[[BASE:.*]], %{{.*}}, %{{.*}}, %{{.*}} = memref.extract_strided_metadata %[[RESULT]]
// TEST-NEXT: scf.if %[[NOT_COND]] {
// TEST-NEXT:   test.dealloc_buffer %[[BASE]]
// TEST-NEXT: }
//  TEST-NOT: memref.dealloc

func.func @mixed_allocation_ops(%c: i1) -> f32 {
  %c0 = arith.constant 0 : index
  %0 = scf.if %c -> memref<16xf32> {
    %1 = memref.alloc() : memref<16xf32>
    scf.yield %1 : memref<16xf32>
  } else {
    %2 = test.alloc_buffer : memref<16xf32>
    scf.yield %2 : memref<16xf32>
  }
  %3 = memref.load %0[%c0] : memref<16xf32>
  return %3 : f32
}

// A `bufferization.clone` in the input is not owned by either run: the
// returned clone is copied and is never deallocated.

// MEMREF-LABEL: func @clone_in_input
//  MEMREF-SAME: (%[[ARG:.*]]: memref<4xf32>)
//  MEMREF-NEXT:   %[[CLONE:.*]] = bufferization.clone %[[ARG]]
//  MEMREF-NEXT:   %[[COPY:.*]] = bufferization.clone %[[CLONE]]
//  MEMREF-NEXT:   return %[[COPY]]

// TEST-LABEL: func @clone_in_input
//  TEST-SAME: (%[[ARG:.*]]: memref<4xf32>)
//  TEST-NEXT:   %[[CLONE:.*]] = bufferization.clone %[[ARG]]
//  TEST-NEXT:   %[[COPY:.*]] = test.alloc_buffer
//  TEST-NEXT:   test.copy(%[[CLONE]], %[[COPY]])
//  TEST-NEXT:   return %[[COPY]]

func.func @clone_in_input(%arg: memref<4xf32>) -> memref<4xf32> {
  %0 = bufferization.clone %arg : memref<4xf32> to memref<4xf32>
  return %0 : memref<4xf32>
}
