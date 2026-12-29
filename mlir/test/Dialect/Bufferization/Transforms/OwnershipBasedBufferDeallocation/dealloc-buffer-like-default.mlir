// RUN: mlir-opt -verify-diagnostics -ownership-based-buffer-deallocation \
// RUN:   -split-input-file %s | FileCheck %s

// `memref.alloc` supports memrefs only: a run for it deallocates the memref
// and leaves a value of any other buffer-like type as it is, with no ownership
// forwarded across the branch, no copy of the returned argument and no
// deallocation of the call's result.

// CHECK-LABEL: func @memref_alloc_ignores_other_buffers(
//  CHECK-SAME:     %[[cond:.*]]: i1, %[[arg:.*]]: !test.test_memref<[4], f32>)
//       CHECK:   %[[alloc:.*]] = memref.alloc
//   CHECK-NOT:   bufferization.dealloc
//       CHECK:   %[[result:.*]] = call @make()
//  CHECK-NEXT:   %[[base:[^,]*]], {{.*}} = memref.extract_strided_metadata %[[alloc]]
//   CHECK-NOT:   bufferization.dealloc
//       CHECK:   bufferization.dealloc (%[[base]] : memref<f32>) if (%{{[^)]*}}){{$}}
//   CHECK-NOT:   bufferization.dealloc
//       CHECK:   bufferization.dealloc (%[[base]] : memref<f32>) if (%{{[^)]*}}){{$}}
//  CHECK-NEXT:   cf.cond_br %[[cond]], ^[[bb1:bb[0-9]+]](%[[arg]] : !test.test_memref<[4], f32>), ^[[bb2:bb[0-9]+]]{{$}}
//       CHECK: ^[[bb1]](%[[x:.*]]: !test.test_memref<[4], f32>):
//   CHECK-NOT:   bufferization
//       CHECK:   return %[[x]] : !test.test_memref<[4], f32>
//       CHECK: ^[[bb2]]:
//  CHECK-NEXT:   return %[[result]] : !test.test_memref<[4], f32>
func.func private @use(!test.test_memref<[4], f32>)
func.func private @make() -> !test.test_memref<[4], f32>
func.func private @use_memref(memref<4xf32>)

func.func @memref_alloc_ignores_other_buffers(
    %c: i1, %a: !test.test_memref<[4], f32>) -> !test.test_memref<[4], f32> {
  %m = memref.alloc() : memref<4xf32>
  call @use_memref(%m) : (memref<4xf32>) -> ()
  %r = call @make() : () -> !test.test_memref<[4], f32>
  cf.cond_br %c, ^bb1(%a : !test.test_memref<[4], f32>), ^bb2
^bb1(%x: !test.test_memref<[4], f32>):
  call @use(%x) : (!test.test_memref<[4], f32>) -> ()
  return %x : !test.test_memref<[4], f32>
^bb2:
  return %r : !test.test_memref<[4], f32>
}

// -----

// A `test.dealloc_buffer` of a value of a type `memref.alloc` does not support
// is not a deallocation to a run for it.

// CHECK-LABEL: func @memref_alloc_ignores_other_free(
//  CHECK-SAME:     %[[arg:.*]]: !test.test_memref<[4], f32>)
//       CHECK:   %[[alloc:.*]] = memref.alloc
//  CHECK-NEXT:   test.dealloc_buffer %[[arg]] : !test.test_memref<[4], f32>
//  CHECK-NEXT:   %[[base:[^,]*]], {{.*}} = memref.extract_strided_metadata %[[alloc]]
//  CHECK-NEXT:   bufferization.dealloc (%[[base]] : memref<f32>) if (%{{[^)]*}}){{$}}
//  CHECK-NEXT:   return
func.func @memref_alloc_ignores_other_free(%a: !test.test_memref<[4], f32>) {
  %m = memref.alloc() : memref<4xf32>
  test.dealloc_buffer %a : !test.test_memref<[4], f32>
  return
}
