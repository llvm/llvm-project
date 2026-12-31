// RUN: fir-opt %s --pass-pipeline="builtin.module(acc-initialize-fir-analyses,func.func(acc-cg-to-gpu))" | FileCheck %s

// Verify that gang-private acc.private_local of !fir.logical<K> computes its
// shared-memory upper bound via OpenACCSupport and lowers cleanly to GPU
// shared memory without asserting.

// CHECK-LABEL: func.func @gang_private_logical
// CHECK:       gpu.launch
// CHECK:       %[[SHMEM:.*]] = acc.gpu_shared_memory <num_copies = 1, static_upper_bound_bytes = 4> : () -> memref<!fir.logical<4>, #gpu.address_space<workgroup>>
// CHECK:       %[[CAST:.*]] = memref.memory_space_cast %[[SHMEM]] : memref<!fir.logical<4>, #gpu.address_space<workgroup>> to memref<!fir.logical<4>>
// CHECK:       memref.store %{{.*}}, %[[CAST]][] : memref<!fir.logical<4>>
// CHECK:       memref.load %[[CAST]][] : memref<!fir.logical<4>>

func.func @gang_private_logical(%val: !fir.logical<4>) {
  %c4 = arith.constant 4 : index
  %c64 = arith.constant 64 : index
  %bx = acc.par_width %c4 par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c64 par_dim(#acc.par_dim<thread_x>)
  %priv = acc.privatize {acc.active_par_dims = #acc<active_par_dims[block_x]>} : () -> !acc.private_type<memref<!fir.logical<4>>>
  acc.compute_region launch(%kbx = %bx, %ktx = %tx) ins(%v = %val, %p = %priv) : (!fir.logical<4>, !acc.private_type<memref<!fir.logical<4>>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    scf.parallel (%bx_iv) = (%c0) to (%kbx) step (%c1) {
      %loc = acc.private_local %p {acc.active_par_dims = #acc<active_par_dims[block_x]>} : (!acc.private_type<memref<!fir.logical<4>>>) -> memref<!fir.logical<4>>
      acc.predicate_region {
        memref.store %v, %loc[] : memref<!fir.logical<4>>
      }
      scf.parallel (%tx_iv) = (%c0) to (%ktx) step (%c1) {
        %ld = memref.load %loc[] : memref<!fir.logical<4>>
        scf.reduce
      } {acc.par_dims = #acc<par_dims[thread_x]>}
      scf.reduce
    } {acc.par_dims = #acc<par_dims[block_x]>}
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}
