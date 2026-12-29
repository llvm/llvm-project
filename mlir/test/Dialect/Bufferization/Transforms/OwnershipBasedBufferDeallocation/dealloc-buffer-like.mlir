// RUN: mlir-opt -verify-diagnostics \
// RUN:   -ownership-based-buffer-deallocation=allocation-op=test.alloc_buffer \
// RUN:   -split-input-file %s | FileCheck %s
// RUN: mlir-opt -verify-diagnostics \
// RUN:   -ownership-based-buffer-deallocation="allocation-op=test.alloc_buffer private-function-dynamic-ownership=true" \
// RUN:   -split-input-file %s | FileCheck %s --check-prefix=CHECK-DYNAMIC
// RUN: mlir-opt -verify-diagnostics \
// RUN:   -buffer-deallocation-pipeline=allocation-op=test.alloc_buffer \
// RUN:   -split-input-file %s | FileCheck %s --check-prefix=PIPELINE

// A value of a buffer-like type that is not a memref is deallocated as it is
// when it dies.

// CHECK-LABEL: func @buffer_like_dies_in_its_block(
//       CHECK:   %[[true:.*]] = arith.constant true
//       CHECK:   %[[buffer:.*]] = test.alloc_buffer
//   CHECK-NOT:   memref.extract_strided_metadata
//       CHECK:   bufferization.dealloc (%[[buffer]] : !test.test_memref<[4], f32>) if (%[[true]]){{$}}
//  CHECK-NEXT:   return
func.func @buffer_like_dies_in_its_block() {
  %0 = test.alloc_buffer : !test.test_memref<[4], f32>
  return
}

// -----

// The ownership of a buffer-like value forwarded to a successor block is
// forwarded with it, and the value is deallocated in the block where it dies.

// CHECK-LABEL: func @buffer_like_forwarded(
//       CHECK:   %[[true:.*]] = arith.constant true
//       CHECK:   %[[buffer:.*]] = test.alloc_buffer
//       CHECK:   %[[owned:.*]] = bufferization.dealloc (%[[buffer]] : !test.test_memref<[4], f32>) if (%[[true]]) retain (%[[buffer]] : !test.test_memref<[4], f32>)
//       CHECK:   cf.br ^[[bb1:.*]](%[[buffer]], %[[owned]] : !test.test_memref<[4], f32>, i1)
//       CHECK: ^[[bb1]](%[[arg:.*]]: !test.test_memref<[4], f32>, %[[cond:.*]]: i1):
//       CHECK:   bufferization.dealloc (%[[arg]] : !test.test_memref<[4], f32>) if (%[[cond]]){{$}}
//  CHECK-NEXT:   return
func.func @buffer_like_forwarded() {
  %0 = test.alloc_buffer : !test.test_memref<[4], f32>
  cf.br ^bb1(%0 : !test.test_memref<[4], f32>)
^bb1(%1: !test.test_memref<[4], f32>):
  return
}

// -----

// A conditional branch forwards the ownership of a buffer-like value with the
// value to the successor it is passed to, and deallocates the value before
// branching to the successor it is not passed to.

// CHECK-LABEL: func @buffer_like_cond_br(
//  CHECK-SAME:     %[[cond:.*]]: i1)
//       CHECK:   %[[true:.*]] = arith.constant true
//       CHECK:   %[[buffer:.*]] = test.alloc_buffer
//       CHECK:   %[[then:.*]] = arith.andi %[[true]], %[[cond]]
//       CHECK:   %[[owned:.*]] = bufferization.dealloc (%[[buffer]] : !test.test_memref<[4], f32>) if (%[[then]]) retain (%[[buffer]] : !test.test_memref<[4], f32>)
//       CHECK:   %[[negate:.*]] = arith.constant true
//       CHECK:   %[[not:.*]] = arith.xori %[[negate]], %[[cond]]
//       CHECK:   %[[else:.*]] = arith.andi %[[true]], %[[not]]
//       CHECK:   bufferization.dealloc (%[[buffer]] : !test.test_memref<[4], f32>) if (%[[else]]){{$}}
//  CHECK-NEXT:   cf.cond_br %[[cond]], ^[[bb1:bb[0-9]+]](%[[buffer]], %[[owned]] : !test.test_memref<[4], f32>, i1), ^[[bb2:bb[0-9]+]]{{$}}
//       CHECK: ^[[bb1]](%[[arg:.*]]: !test.test_memref<[4], f32>, %[[argcond:.*]]: i1):
//  CHECK-NEXT:   bufferization.dealloc (%[[arg]] : !test.test_memref<[4], f32>) if (%[[argcond]]){{$}}
//  CHECK-NEXT:   return
//       CHECK: ^[[bb2]]:
//  CHECK-NEXT:   return
func.func @buffer_like_cond_br(%arg0: i1) {
  %0 = test.alloc_buffer : !test.test_memref<[4], f32>
  cf.cond_br %arg0, ^bb1(%0 : !test.test_memref<[4], f32>), ^bb2
^bb1(%1: !test.test_memref<[4], f32>):
  return
^bb2:
  return
}

// -----

// A buffer-like value that is live in a successor block without being passed
// to it is deallocated in that block, and before branching to the successor in
// which it is not live.

// CHECK-LABEL: func @buffer_like_live_in_successor(
//  CHECK-SAME:     %[[cond:.*]]: i1)
//       CHECK:   %[[true:.*]] = arith.constant true
//       CHECK:   %[[buffer:.*]] = test.alloc_buffer
//       CHECK:   %[[then:.*]] = arith.andi %[[true]], %[[cond]]
//       CHECK:   %[[owned:.*]] = bufferization.dealloc (%[[buffer]] : !test.test_memref<[4], f32>) if (%[[then]]) retain (%[[buffer]] : !test.test_memref<[4], f32>)
//       CHECK:   %[[negate:.*]] = arith.constant true
//       CHECK:   %[[not:.*]] = arith.xori %[[negate]], %[[cond]]
//       CHECK:   %[[else:.*]] = arith.andi %[[true]], %[[not]]
//       CHECK:   bufferization.dealloc (%[[buffer]] : !test.test_memref<[4], f32>) if (%[[else]]){{$}}
//  CHECK-NEXT:   cf.cond_br %[[cond]], ^[[bb1:bb[0-9]+]], ^[[bb2:bb[0-9]+]]{{$}}
//       CHECK: ^[[bb1]]:
//       CHECK:   call @use(%[[buffer]])
//  CHECK-NEXT:   bufferization.dealloc (%[[buffer]] : !test.test_memref<[4], f32>) if (%[[owned]]){{$}}
//  CHECK-NEXT:   return
//       CHECK: ^[[bb2]]:
//  CHECK-NEXT:   return
func.func private @use(!test.test_memref<[4], f32>)

func.func @buffer_like_live_in_successor(%arg0: i1) {
  %0 = test.alloc_buffer : !test.test_memref<[4], f32>
  cf.cond_br %arg0, ^bb1, ^bb2
^bb1:
  call @use(%0) : (!test.test_memref<[4], f32>) -> ()
  return
^bb2:
  return
}

// -----

// A public function returns buffers it owns: a buffer-like argument, which it
// does not own, must be cloned before it is returned. `test.alloc_buffer` is
// unable to build a clone of a value of this type.

// expected-error @below {{unable to build a clone for a buffer of type '!test.test_memref<[4], f32>'}}
func.func @buffer_like_argument_returned(%arg0: !test.test_memref<[4], f32>) -> !test.test_memref<[4], f32> {
  return %arg0 : !test.test_memref<[4], f32>
}

// -----

// The pipeline run for the allocation operation frees a buffer that is not a
// memref with the deallocation that the operation builds.

// PIPELINE-LABEL: func @buffer_like_freed(
//       PIPELINE:   %[[buffer:.*]] = test.alloc_buffer
//  PIPELINE-NEXT:   call @use(%[[buffer]])
//  PIPELINE-NEXT:   test.dealloc_buffer %[[buffer]] : !test.test_memref<[4], f32>
//  PIPELINE-NEXT:   return
func.func private @use(!test.test_memref<[4], f32>)

func.func @buffer_like_freed() {
  %0 = test.alloc_buffer : !test.test_memref<[4], f32>
  call @use(%0) : (!test.test_memref<[4], f32>) -> ()
  return
}

// -----

// A buffer-like result of a call to an external function is owned by the
// caller, which deallocates it.

// CHECK-LABEL: func @buffer_like_call_result(
//       CHECK:   %[[true:.*]] = arith.constant true
//       CHECK:   %[[buffer:.*]] = call @make()
//  CHECK-NEXT:   bufferization.dealloc (%[[buffer]] : !test.test_memref<[4], f32>) if (%[[true]]){{$}}
//  CHECK-NEXT:   return

// PIPELINE-LABEL: func @buffer_like_call_result(
//       PIPELINE:   %[[buffer:.*]] = call @make()
//  PIPELINE-NEXT:   test.dealloc_buffer %[[buffer]] : !test.test_memref<[4], f32>
//  PIPELINE-NEXT:   return
func.func private @make() -> !test.test_memref<[4], f32>

func.func @buffer_like_call_result() {
  %0 = call @make() : () -> !test.test_memref<[4], f32>
  return
}

// -----

// With dynamic ownership of private functions, a private function returns the
// ownership of a buffer-like value with the value, and its caller deallocates
// the value under that ownership.

// CHECK-DYNAMIC-LABEL: func private @buffer_like_private() -> (!test.test_memref<[4], f32>, i1)
//       CHECK-DYNAMIC:   %[[true:.*]] = arith.constant true
//       CHECK-DYNAMIC:   %[[buffer:.*]] = test.alloc_buffer
//       CHECK-DYNAMIC:   %[[owned:.*]] = bufferization.dealloc (%[[buffer]] : !test.test_memref<[4], f32>) if (%[[true]]) retain (%[[buffer]] : !test.test_memref<[4], f32>)
//  CHECK-DYNAMIC-NEXT:   return %[[buffer]], %[[owned]] : !test.test_memref<[4], f32>, i1

// CHECK-DYNAMIC-LABEL: func @buffer_like_private_call_result(
//       CHECK-DYNAMIC:   %[[call:.*]]:2 = call @buffer_like_private()
//  CHECK-DYNAMIC-NEXT:   bufferization.dealloc (%[[call]]#0 : !test.test_memref<[4], f32>) if (%[[call]]#1){{$}}
//  CHECK-DYNAMIC-NEXT:   return
func.func private @buffer_like_private() -> !test.test_memref<[4], f32> {
  %0 = test.alloc_buffer : !test.test_memref<[4], f32>
  return %0 : !test.test_memref<[4], f32>
}

func.func @buffer_like_private_call_result() {
  %0 = call @buffer_like_private() : () -> !test.test_memref<[4], f32>
  return
}

// -----

// An `scf.if` yields the ownership of a buffer-like value with the value: the
// branch that allocates the value yields its ownership, the branch that yields
// a value allocated outside the `scf.if` does not.

// CHECK-LABEL: func @buffer_like_scf_if(
//  CHECK-SAME:     %[[cond:.*]]: i1)
//       CHECK:   %[[true:.*]] = arith.constant true
//       CHECK:   %[[outer:.*]] = test.alloc_buffer
//       CHECK:   %[[if:.*]]:2 = scf.if %[[cond]] -> (!test.test_memref<[4], f32>, i1) {
//       CHECK:     %[[inner_true:.*]] = arith.constant true
//       CHECK:     %[[inner:.*]] = test.alloc_buffer
//       CHECK:     %[[owned:.*]] = bufferization.dealloc (%[[inner]] : !test.test_memref<[4], f32>) if (%[[inner_true]]) retain (%[[inner]] : !test.test_memref<[4], f32>)
//  CHECK-NEXT:     scf.yield %[[inner]], %[[owned]] : !test.test_memref<[4], f32>, i1
//  CHECK-NEXT:   } else {
//  CHECK-NEXT:     %[[unowned:.*]] = bufferization.dealloc retain (%[[outer]] : !test.test_memref<[4], f32>)
//  CHECK-NEXT:     scf.yield %[[outer]], %[[unowned]] : !test.test_memref<[4], f32>, i1
//       CHECK:   call @use(%[[if]]#0)
//  CHECK-NEXT:   bufferization.dealloc (%[[outer]], %[[if]]#0 : !test.test_memref<[4], f32>, !test.test_memref<[4], f32>) if (%[[true]], %[[if]]#1){{$}}
//  CHECK-NEXT:   return
func.func private @use(!test.test_memref<[4], f32>)

func.func @buffer_like_scf_if(%arg0: i1) {
  %0 = test.alloc_buffer : !test.test_memref<[4], f32>
  %1 = scf.if %arg0 -> !test.test_memref<[4], f32> {
    %2 = test.alloc_buffer : !test.test_memref<[4], f32>
    scf.yield %2 : !test.test_memref<[4], f32>
  } else {
    scf.yield %0 : !test.test_memref<[4], f32>
  }
  call @use(%1) : (!test.test_memref<[4], f32>) -> ()
  return
}

// -----

// A value that an operation makes from a buffer-like value may be a view of
// it: forwarded to a successor block, it is deallocated there as it is.

// CHECK-LABEL: func @buffer_like_view(
//       CHECK:   %[[true:.*]] = arith.constant true
//       CHECK:   %[[buffer:.*]] = test.alloc_buffer
//       CHECK:   %[[view:.*]] = builtin.unrealized_conversion_cast %[[buffer]]
//  CHECK-NEXT:   %[[owned:.*]] = bufferization.dealloc (%[[buffer]] : !test.test_memref<[4], f32>) if (%[[true]]) retain (%[[view]] : !test.test_memref<[2], f32>)
//  CHECK-NEXT:   cf.br ^[[bb1:.*]](%[[view]], %[[owned]] : !test.test_memref<[2], f32>, i1)
//       CHECK: ^[[bb1]](%[[arg:.*]]: !test.test_memref<[2], f32>, %[[cond:.*]]: i1):
//       CHECK:   call @use(%[[arg]])
//  CHECK-NEXT:   bufferization.dealloc (%[[arg]] : !test.test_memref<[2], f32>) if (%[[cond]]){{$}}
//  CHECK-NEXT:   return
func.func private @use(!test.test_memref<[2], f32>)

func.func @buffer_like_view() {
  %0 = test.alloc_buffer : !test.test_memref<[4], f32>
  %1 = builtin.unrealized_conversion_cast %0 : !test.test_memref<[4], f32> to !test.test_memref<[2], f32>
  cf.br ^bb1(%1 : !test.test_memref<[2], f32>)
^bb1(%2: !test.test_memref<[2], f32>):
  call @use(%2) : (!test.test_memref<[2], f32>) -> ()
  return
}

// -----

// A value that an operation makes from a buffer-like value takes the ownership
// of that value: a function that allocates a buffer returns a possible view of
// it without a clone.

// CHECK-LABEL: func @buffer_like_view_returned(
//       CHECK:   %[[true:.*]] = arith.constant true
//       CHECK:   %[[buffer:.*]] = test.alloc_buffer
//  CHECK-NEXT:   %[[view:.*]] = builtin.unrealized_conversion_cast %[[buffer]]
//  CHECK-NEXT:   bufferization.dealloc (%[[buffer]] : !test.test_memref<[4], f32>) if (%[[true]]) retain (%[[view]] : !test.test_memref<[2], f32>){{$}}
//  CHECK-NEXT:   return %[[view]]
func.func @buffer_like_view_returned() -> !test.test_memref<[2], f32> {
  %0 = test.alloc_buffer : !test.test_memref<[4], f32>
  %1 = builtin.unrealized_conversion_cast %0 : !test.test_memref<[4], f32> to !test.test_memref<[2], f32>
  return %1 : !test.test_memref<[2], f32>
}

// -----

// An `scf.reduce.return` of a buffer-like value is refused as one of a memref
// is.

func.func @reduce_buffer_like(%lb: index, %ub: index, %step: index,
                              %init: !test.test_memref<[4], f32>)
    -> !test.test_memref<[4], f32> {
  %0 = scf.parallel (%iv) = (%lb) to (%ub) step (%step) init (%init)
      -> !test.test_memref<[4], f32> {
    scf.reduce(%init : !test.test_memref<[4], f32>) {
      ^bb0(%lhs : !test.test_memref<[4], f32>, %rhs: !test.test_memref<[4], f32>):
        // expected-error @below {{only supported when operand is not a buffer}}
        scf.reduce.return %lhs : !test.test_memref<[4], f32>
    }
  }
  func.return %0 : !test.test_memref<[4], f32>
}
