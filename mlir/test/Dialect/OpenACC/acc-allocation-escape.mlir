// RUN: mlir-opt %s -split-input-file -test-acc-allocation-escape | FileCheck %s

// A load and a store through a local alloca do not publish the address.
// The function is both, because it contains both accesses.

// CHECK: candidate: memref.alloca
// CHECK-NEXT: tracked: yes
// CHECK-NEXT: access: ModRef func.func
// CHECK-NEXT: access: Mod memref.store
// CHECK-NEXT: access: Ref memref.load
// CHECK-NEXT: end

func.func @load_and_store() {
  %a = memref.alloca() {test.candidate} : memref<f32>
  %c = arith.constant 0.0 : f32
  memref.store %c, %a[] : memref<f32>
  %v = memref.load %a[] : memref<f32>
  return
}

// -----

// Storing the address into another allocation publishes it.

// CHECK: candidate: memref.alloca
// CHECK-NEXT: tracked: no
// CHECK-NEXT: end

func.func @store_address() {
  %a = memref.alloca() {test.candidate} : memref<f32>
  %slot = memref.alloca() : memref<memref<f32>>
  memref.store %a, %slot[] : memref<memref<f32>>
  return
}

// -----

// Returning the address publishes it.

// CHECK: candidate: memref.alloca
// CHECK-NEXT: tracked: no
// CHECK-NEXT: end

func.func @return_address() -> memref<f32> {
  %a = memref.alloca() {test.candidate} : memref<f32>
  return %a : memref<f32>
}

// -----

// A call that receives the address can keep it.

// CHECK: candidate: memref.alloca
// CHECK-NEXT: tracked: no
// CHECK-NEXT: end

func.func private @use(memref<f32>)

func.func @call_with_address() {
  %a = memref.alloca() {test.candidate} : memref<f32>
  func.call @use(%a) : (memref<f32>) -> ()
  return
}

// -----

// A deallocation whose only effect is freeing this address consumes it.
// The free is not itself a read or a write of the contents.

// CHECK: candidate: memref.alloc
// CHECK-NEXT: tracked: yes
// CHECK-NEXT: access: Ref func.func
// CHECK-NEXT: access: Ref memref.load
// CHECK-NEXT: end

func.func @free_after_load() {
  %a = memref.alloc() {test.candidate} : memref<f32>
  %v = memref.load %a[] : memref<f32>
  memref.dealloc %a : memref<f32>
  return
}

// -----

// A cast is another handle on the same storage. The load through it counts,
// and the cast does not.

// CHECK: candidate: memref.alloca
// CHECK-NEXT: tracked: yes
// CHECK-NEXT: access: Ref func.func
// CHECK-NEXT: access: Ref memref.load
// CHECK-NEXT: end

func.func @load_through_cast() {
  %a = memref.alloca() {test.candidate} : memref<10xf32>
  %c = memref.cast %a : memref<10xf32> to memref<?xf32>
  %i = arith.constant 0 : index
  %v = memref.load %c[%i] : memref<?xf32>
  return
}

// -----

// copyin forwards the device address. copyout consumes both addresses.
// Both are reads of the storage the analysis is tracking.

// CHECK: candidate: memref.alloca
// CHECK-NEXT: tracked: yes
// CHECK-NEXT: access: Ref func.func
// CHECK-NEXT: access: Ref acc.copyin
// CHECK-NEXT: access: Ref memref.load
// CHECK-NEXT: access: Ref acc.copyout
// CHECK-NEXT: end

func.func @copyin_copyout() {
  %a = memref.alloca() {test.candidate} : memref<f32>
  %dev = acc.copyin varPtr(%a : memref<f32>) -> memref<f32>
  %v = memref.load %dev[] : memref<f32>
  acc.copyout accPtr(%dev : memref<f32>) to varPtr(%a : memref<f32>)
  return
}

// -----

// The address reaches acc.parallel through acc.create. The clause forwards
// it and the construct consumes it. Neither reads or writes the memory.

// CHECK: candidate: memref.alloca
// CHECK-NEXT: tracked: yes
// CHECK-NEXT: end

func.func @parallel_operand() {
  %a = memref.alloca() {test.candidate} : memref<f32>
  %dev = acc.create varPtr(%a : memref<f32>) -> memref<f32>
  acc.parallel dataOperands(%dev : memref<f32>) {
  }
  return
}

// -----

// A load inside a compute construct is a read, and the construct is recorded
// because it contains that load.

// CHECK: candidate: memref.alloca
// CHECK-NEXT: tracked: yes
// CHECK-NEXT: access: Ref func.func
// CHECK-NEXT: access: Ref acc.parallel
// CHECK-NEXT: access: Ref memref.load
// CHECK-NEXT: end

func.func @load_in_parallel() {
  %a = memref.alloca() {test.candidate} : memref<f32>
  acc.parallel {
    %v = memref.load %a[] : memref<f32>
    acc.yield
  }
  return
}

// -----

// A load in one branch of a conditional does not publish the address.

// CHECK: candidate: memref.alloca
// CHECK-NEXT: tracked: yes
// CHECK-NEXT: access: Ref func.func
// CHECK-NEXT: access: Ref scf.if
// CHECK-NEXT: access: Ref memref.load
// CHECK-NEXT: end

func.func @load_in_branch(%cond: i1) {
  %a = memref.alloca() {test.candidate} : memref<f32>
  scf.if %cond {
    %v = memref.load %a[] : memref<f32>
  }
  return
}

// -----

// Yielding the address out of a conditional, then returning it, publishes it.

// CHECK: candidate: memref.alloca
// CHECK-NEXT: tracked: no
// CHECK-NEXT: end

func.func @yield_address(%cond: i1) -> memref<f32> {
  %a = memref.alloca() {test.candidate} : memref<f32>
  %p = scf.if %cond -> (memref<f32>) {
    scf.yield %a : memref<f32>
  } else {
    scf.yield %a : memref<f32>
  }
  return %p : memref<f32>
}

// -----

// A private global addressed only in this function is a local allocation.

// CHECK: candidate: memref.get_global
// CHECK-NEXT: tracked: yes
// CHECK-NEXT: access: Mod func.func
// CHECK-NEXT: access: Mod memref.store
// CHECK-NEXT: end

memref.global "private" @local_global : memref<f32> = uninitialized

func.func @store_private_global() {
  %g = memref.get_global @local_global : memref<f32> {test.candidate}
  %c = arith.constant 1.0 : f32
  memref.store %c, %g[] : memref<f32>
  return
}

// -----

// A public global can be addressed from anywhere, so it is not tracked.

// CHECK: candidate: memref.get_global
// CHECK-NEXT: tracked: no
// CHECK-NEXT: end

memref.global @public_global : memref<f32> = uninitialized

func.func @load_public_global() {
  %g = memref.get_global @public_global : memref<f32> {test.candidate}
  %v = memref.load %g[] : memref<f32>
  return
}

// -----

// A private global addressed from two functions is not a local allocation.

// CHECK: candidate: memref.get_global
// CHECK-NEXT: tracked: no
// CHECK-NEXT: end

memref.global "private" @shared_global : memref<f32> = uninitialized

func.func @use_shared_global() {
  %g = memref.get_global @shared_global : memref<f32> {test.candidate}
  %v = memref.load %g[] : memref<f32>
  return
}

func.func @use_shared_global_again() {
  %g = memref.get_global @shared_global : memref<f32>
  %v = memref.load %g[] : memref<f32>
  return
}

// -----

// reduction_combine reads the source and reads and writes the destination.
// The source is not an escape: the write names the destination.

// CHECK: candidate: memref.alloca
// CHECK-NEXT: tracked: yes
// CHECK-NEXT: access: Ref func.func
// CHECK-NEXT: access: Ref acc.reduction_combine
// CHECK-NEXT: end
// CHECK: candidate: memref.alloca
// CHECK-NEXT: tracked: yes
// CHECK-NEXT: access: ModRef func.func
// CHECK-NEXT: access: ModRef acc.reduction_combine
// CHECK-NEXT: end

func.func @reduction_combine() {
  %src = memref.alloca() {test.candidate} : memref<i32>
  %dst = memref.alloca() {test.candidate} : memref<i32>
  acc.reduction_combine %src into %dst <add> : memref<i32>
  return
}

// -----

// reduction_accumulate reads and writes the reduction variable.

// CHECK: candidate: memref.alloca
// CHECK-NEXT: tracked: yes
// CHECK-NEXT: access: ModRef func.func
// CHECK-NEXT: access: ModRef acc.reduction_accumulate
// CHECK-NEXT: end

func.func @reduction_accumulate() {
  %c0 = arith.constant 0 : i32
  %private = memref.alloca() {test.candidate} : memref<i32>
  acc.reduction_accumulate %c0 to %private <add>
      par_dims(#acc<par_dims[thread_x]>) : i32 -> memref<i32>
  return
}
