// RUN: mlir-opt %s -pass-pipeline='builtin.module(func.func(affine-loop-fusion{mode=producer maximal}))' | FileCheck %s

// Opaque func.call on a producer-consumer memref must block fusion.
// CHECK-LABEL: func @fusion_blocked_by_opaque_call_on_shared_memref
func.func private @opaque(memref<32xf64>)
func.func @fusion_blocked_by_opaque_call_on_shared_memref(
    %in: memref<32xf64>, %comm: memref<32xf64>, %out: memref<32xf64>) {
  affine.for %i = 0 to 16 {
    %a = affine.load %in[%i] : memref<32xf64>
    %b = arith.addf %a, %a : f64
    affine.store %b, %comm[%i] : memref<32xf64>
    func.call @opaque(%comm) : (memref<32xf64>) -> ()
  }
  affine.for %j = 0 to 16 {
    %c = affine.load %comm[%j] : memref<32xf64>
    %d = arith.addf %c, %c : f64
    affine.store %d, %out[%j] : memref<32xf64>
  }
  // CHECK: affine.for
  // CHECK: func.call @opaque
  // CHECK: affine.for
  return
}

// CHECK-LABEL: func @fusion_still_happens_without_opaque_effect
func.func @fusion_still_happens_without_opaque_effect(
    %in: memref<32xf64>, %comm: memref<32xf64>, %out: memref<32xf64>) {
  affine.for %i = 0 to 16 {
    %a = affine.load %in[%i] : memref<32xf64>
    %b = arith.addf %a, %a : f64
    affine.store %b, %comm[%i] : memref<32xf64>
  }
  affine.for %j = 0 to 16 {
    %c = affine.load %comm[%j] : memref<32xf64>
    %d = arith.addf %c, %c : f64
    affine.store %d, %out[%j] : memref<32xf64>
  }
  // CHECK: affine.for
  // CHECK-NOT: affine.for
  return
}

// A call on an unrelated memref must not block fusion of %comm.
// CHECK-LABEL: func @call_on_unrelated_memref_does_not_block_fusion
func.func @call_on_unrelated_memref_does_not_block_fusion(
    %in: memref<32xf64>, %comm: memref<32xf64>,
    %scratch: memref<32xf64>, %out: memref<32xf64>) {
  affine.for %i = 0 to 16 {
    %a = affine.load %in[%i] : memref<32xf64>
    %b = arith.addf %a, %a : f64
    affine.store %b, %comm[%i] : memref<32xf64>
    func.call @opaque(%scratch) : (memref<32xf64>) -> ()
  }
  affine.for %j = 0 to 16 {
    %c = affine.load %comm[%j] : memref<32xf64>
    %d = arith.addf %c, %c : f64
    affine.store %d, %out[%j] : memref<32xf64>
  }
  // CHECK: affine.for
  // CHECK: func.call @opaque
  // CHECK-NOT: affine.for
  return
}

// Value-less read effects may access any memref.
// CHECK-LABEL: func @fusion_blocked_by_valueless_read
func.func @fusion_blocked_by_valueless_read(
    %in: memref<32xf64>, %comm: memref<32xf64>, %out: memref<32xf64>) {
  affine.for %i = 0 to 16 {
    %a = affine.load %in[%i] : memref<32xf64>
    %b = arith.addf %a, %a : f64
    affine.store %b, %comm[%i] : memref<32xf64>
    %unused = "test.side_effect_op"() {effects = [{effect = "read"}]} : () -> i32
  }
  affine.for %j = 0 to 16 {
    %c = affine.load %comm[%j] : memref<32xf64>
    %d = arith.addf %c, %c : f64
    affine.store %d, %out[%j] : memref<32xf64>
  }
  // CHECK: affine.for
  // CHECK: "test.side_effect_op"() {effects = [{effect = "read"}]}
  // CHECK: affine.for
  return
}


// Value-less write effects may access any memref.
// CHECK-LABEL: func @fusion_blocked_by_valueless_write
func.func @fusion_blocked_by_valueless_write(
    %in: memref<32xf64>, %comm: memref<32xf64>, %out: memref<32xf64>) {
  affine.for %i = 0 to 16 {
    %a = affine.load %in[%i] : memref<32xf64>
    %b = arith.addf %a, %a : f64
    affine.store %b, %comm[%i] : memref<32xf64>
    %unused = "test.side_effect_op"() {effects = [{effect = "write"}]} : () -> i32
  }
  affine.for %j = 0 to 16 {
    %c = affine.load %comm[%j] : memref<32xf64>
    %d = arith.addf %c, %c : f64
    affine.store %d, %out[%j] : memref<32xf64>
  }
  // CHECK: affine.for
  // CHECK: "test.side_effect_op"() {effects = [{effect = "write"}]}
  // CHECK: affine.for
  return
}


// Value-less free effects may access any memref.
// CHECK-LABEL: func @fusion_blocked_by_valueless_free
func.func @fusion_blocked_by_valueless_free(
    %in: memref<32xf64>, %comm: memref<32xf64>, %out: memref<32xf64>) {
  affine.for %i = 0 to 16 {
    %a = affine.load %in[%i] : memref<32xf64>
    %b = arith.addf %a, %a : f64
    affine.store %b, %comm[%i] : memref<32xf64>
    %unused = "test.side_effect_op"() {effects = [{effect = "free"}]} : () -> i32
  }
  affine.for %j = 0 to 16 {
    %c = affine.load %comm[%j] : memref<32xf64>
    %d = arith.addf %c, %c : f64
    affine.store %d, %out[%j] : memref<32xf64>
  }
  // CHECK: affine.for
  // CHECK: "test.side_effect_op"() {effects = [{effect = "free"}]}
  // CHECK: affine.for
  return
}


// Allocation alone is not a read/write/free effect on shared memory.
// CHECK-LABEL: func @valueless_allocate_does_not_block_fusion
func.func @valueless_allocate_does_not_block_fusion(
    %in: memref<32xf64>, %comm: memref<32xf64>, %out: memref<32xf64>) {
  affine.for %i = 0 to 16 {
    %a = affine.load %in[%i] : memref<32xf64>
    %b = arith.addf %a, %a : f64
    affine.store %b, %comm[%i] : memref<32xf64>
    %unused = "test.side_effect_op"() {effects = [{effect = "allocate"}]} : () -> i32
  }
  affine.for %j = 0 to 16 {
    %c = affine.load %comm[%j] : memref<32xf64>
    %d = arith.addf %c, %c : f64
    affine.store %d, %out[%j] : memref<32xf64>
  }
  // CHECK: affine.for
  // CHECK: "test.side_effect_op"() {effects = [{effect = "allocate"}]}
  // CHECK-NOT: affine.for
  return
}

// Opaque call effects in the consumer also require the full producer to finish.
// CHECK-LABEL: func @fusion_blocked_by_opaque_consumer_call
func.func @fusion_blocked_by_opaque_consumer_call(
    %in: memref<32xf64>, %comm: memref<32xf64>, %out: memref<32xf64>) {
  affine.for %i = 0 to 16 {
    %a = affine.load %in[%i] : memref<32xf64>
    %b = arith.addf %a, %a : f64
    affine.store %b, %comm[%i] : memref<32xf64>
  }
  affine.for %j = 0 to 16 {
    func.call @opaque(%comm) : (memref<32xf64>) -> ()
    %c = affine.load %comm[%j] : memref<32xf64>
    %d = arith.addf %c, %c : f64
    affine.store %d, %out[%j] : memref<32xf64>
  }
  // CHECK: affine.for
  // CHECK: affine.for
  // CHECK: func.call @opaque
  return
}


// Opaque read effects in the consumer also require the full producer to finish.
// CHECK-LABEL: func @fusion_blocked_by_opaque_consumer_read
func.func @fusion_blocked_by_opaque_consumer_read(
    %in: memref<32xf64>, %comm: memref<32xf64>, %out: memref<32xf64>) {
  affine.for %i = 0 to 16 {
    %a = affine.load %in[%i] : memref<32xf64>
    %b = arith.addf %a, %a : f64
    affine.store %b, %comm[%i] : memref<32xf64>
  }
  affine.for %j = 0 to 16 {
    %unused = "test.side_effect_op"() {effects = [{effect = "read"}]} : () -> i32
    %c = affine.load %comm[%j] : memref<32xf64>
    %d = arith.addf %c, %c : f64
    affine.store %d, %out[%j] : memref<32xf64>
  }
  // CHECK: affine.for
  // CHECK: affine.for
  // CHECK: "test.side_effect_op"() {effects = [{effect = "read"}]}
  return
}


// Opaque write effects in the consumer also require the full producer to finish.
// CHECK-LABEL: func @fusion_blocked_by_opaque_consumer_write
func.func @fusion_blocked_by_opaque_consumer_write(
    %in: memref<32xf64>, %comm: memref<32xf64>, %out: memref<32xf64>) {
  affine.for %i = 0 to 16 {
    %a = affine.load %in[%i] : memref<32xf64>
    %b = arith.addf %a, %a : f64
    affine.store %b, %comm[%i] : memref<32xf64>
  }
  affine.for %j = 0 to 16 {
    %unused = "test.side_effect_op"() {effects = [{effect = "write"}]} : () -> i32
    %c = affine.load %comm[%j] : memref<32xf64>
    %d = arith.addf %c, %c : f64
    affine.store %d, %out[%j] : memref<32xf64>
  }
  // CHECK: affine.for
  // CHECK: affine.for
  // CHECK: "test.side_effect_op"() {effects = [{effect = "write"}]}
  return
}


// Opaque free effects in the consumer also require the full producer to finish.
// CHECK-LABEL: func @fusion_blocked_by_opaque_consumer_free
func.func @fusion_blocked_by_opaque_consumer_free(
    %in: memref<32xf64>, %comm: memref<32xf64>, %out: memref<32xf64>) {
  affine.for %i = 0 to 16 {
    %a = affine.load %in[%i] : memref<32xf64>
    %b = arith.addf %a, %a : f64
    affine.store %b, %comm[%i] : memref<32xf64>
  }
  affine.for %j = 0 to 16 {
    %unused = "test.side_effect_op"() {effects = [{effect = "free"}]} : () -> i32
    %c = affine.load %comm[%j] : memref<32xf64>
    %d = arith.addf %c, %c : f64
    affine.store %d, %out[%j] : memref<32xf64>
  }
  // CHECK: affine.for
  // CHECK: affine.for
  // CHECK: "test.side_effect_op"() {effects = [{effect = "free"}]}
  return
}

// The affine store/load on %comm makes the nests fusion candidates, but the
// reversed access on %other creates a second dependence. A non-affine access
// in either nest prevents the slice analysis from proving fusion legal.

// CHECK-LABEL: func @non_affine_producer_load
// CHECK: affine.for
// CHECK: memref.load
// CHECK: affine.for
// CHECK: affine.store
func.func @non_affine_producer_load(%comm: memref<16xi32>, %other: memref<16xi32>) {
  affine.for %i = 0 to 16 {
    %v = memref.load %other[%i] : memref<16xi32>
    affine.store %v, %comm[%i] : memref<16xi32>
  }
  affine.for %j = 0 to 16 {
    %v = affine.load %comm[%j] : memref<16xi32>
    affine.store %v, %other[15 - %j] : memref<16xi32>
  }
  return
}

// CHECK-LABEL: func @non_affine_producer_store
// CHECK: affine.for
// CHECK: memref.store
// CHECK: affine.for
// CHECK: affine.load
func.func @non_affine_producer_store(%comm: memref<16xi32>, %other: memref<16xi32>,
                                     %out: memref<16xi32>) {
  affine.for %i = 0 to 16 {
    %v = arith.index_cast %i : index to i32
    affine.store %v, %comm[%i] : memref<16xi32>
    memref.store %v, %other[%i] : memref<16xi32>
  }
  affine.for %j = 0 to 16 {
    %a = affine.load %comm[%j] : memref<16xi32>
    %b = affine.load %other[15 - %j] : memref<16xi32>
    %v = arith.addi %a, %b : i32
    affine.store %v, %out[%j] : memref<16xi32>
  }
  return
}

// CHECK-LABEL: func @non_affine_consumer_load
// CHECK: affine.for
// CHECK: affine.store
// CHECK: affine.for
// CHECK: memref.load
func.func @non_affine_consumer_load(%comm: memref<16xi32>, %other: memref<16xi32>,
                                    %out: memref<16xi32>) {
  affine.for %i = 0 to 16 {
    %v = arith.index_cast %i : index to i32
    affine.store %v, %comm[%i] : memref<16xi32>
    affine.store %v, %other[15 - %i] : memref<16xi32>
  }
  affine.for %j = 0 to 16 {
    %a = affine.load %comm[%j] : memref<16xi32>
    %b = memref.load %other[%j] : memref<16xi32>
    %v = arith.addi %a, %b : i32
    affine.store %v, %out[%j] : memref<16xi32>
  }
  return
}

// CHECK-LABEL: func @non_affine_consumer_store
// CHECK: affine.for
// CHECK: affine.load
// CHECK: affine.for
// CHECK: memref.store
func.func @non_affine_consumer_store(%comm: memref<16xi32>, %other: memref<16xi32>) {
  affine.for %i = 0 to 16 {
    %v = affine.load %other[15 - %i] : memref<16xi32>
    affine.store %v, %comm[%i] : memref<16xi32>
  }
  affine.for %j = 0 to 16 {
    %v = affine.load %comm[%j] : memref<16xi32>
    memref.store %v, %other[%j] : memref<16xi32>
  }
  return
}

// Sharing a read-only input does not introduce a dependence.
// CHECK-LABEL: func @non_affine_shared_reads
// CHECK: affine.for
// CHECK-NOT: affine.for
// CHECK: memref.load
// CHECK-NOT: affine.for
// CHECK: return
func.func @non_affine_shared_reads(%comm: memref<16xi32>, %in: memref<16xi32>,
                                   %out: memref<16xi32>) {
  affine.for %i = 0 to 16 {
    %v = memref.load %in[%i] : memref<16xi32>
    affine.store %v, %comm[%i] : memref<16xi32>
  }
  affine.for %j = 0 to 16 {
    %a = affine.load %comm[%j] : memref<16xi32>
    %b = affine.load %in[15 - %j] : memref<16xi32>
    %v = arith.addi %a, %b : i32
    affine.store %v, %out[%j] : memref<16xi32>
  }
  return
}

// Neither access to %other is part of the affine slice.
// CHECK-LABEL: func @non_affine_in_both_nests
// CHECK: affine.for
// CHECK: memref.store
// CHECK: affine.for
// CHECK: memref.load
func.func @non_affine_in_both_nests(%comm: memref<16xi32>, %other: memref<16xi32>,
                                    %out: memref<16xi32>) {
  %last = arith.constant 15 : index
  affine.for %i = 0 to 16 {
    %v = arith.index_cast %i : index to i32
    affine.store %v, %comm[%i] : memref<16xi32>
    memref.store %v, %other[%i] : memref<16xi32>
  }
  affine.for %j = 0 to 16 {
    %a = affine.load %comm[%j] : memref<16xi32>
    %b = memref.load %other[%last] : memref<16xi32>
    %v = arith.addi %a, %b : i32
    affine.store %v, %out[%j] : memref<16xi32>
  }
  return
}

// Output dependences matter even if neither nest reads %other.
// CHECK-LABEL: func @non_affine_output_dependence
// CHECK: affine.for
// CHECK: memref.store
// CHECK: affine.for
// CHECK: affine.store
func.func @non_affine_output_dependence(%comm: memref<16xi32>,
                                        %other: memref<16xi32>) {
  affine.for %i = 0 to 16 {
    %v = arith.index_cast %i : index to i32
    affine.store %v, %comm[%i] : memref<16xi32>
    memref.store %v, %other[%i] : memref<16xi32>
  }
  affine.for %j = 0 to 16 {
    %v = affine.load %comm[%j] : memref<16xi32>
    affine.store %v, %other[15 - %j] : memref<16xi32>
  }
  return
}
