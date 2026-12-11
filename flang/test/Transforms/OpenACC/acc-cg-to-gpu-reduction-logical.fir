// RUN: fir-opt %s --split-input-file --pass-pipeline="builtin.module(func.func(acc-cg-to-gpu))" | FileCheck %s

// Verify that !fir.logical<K> reductions lower through acc::ReducibleType:
// - gpu.all_reduce operates on normalized i1 values (converted with fir.convert)
// - acc.atomic.update and non-atomic combines use FIR logical ops rather than
//   arith integer ops on !fir.logical<K>.

// CHECK-LABEL: func.func @logical_land_reduction
// CHECK:       gpu.launch
// CHECK:       %[[B:.*]] = fir.convert %[[VAL:.*]] : (!fir.logical<4>) -> i1
// CHECK:       %[[RED:.*]] = gpu.all_reduce and %[[B]] uniform {
// CHECK:       } {acc.par_dims = #acc<par_dims[block_x, thread_x]>} : (i1) -> i1
// CHECK:       %[[RES:.*]] = fir.convert %[[RED]] : (i1) -> !fir.logical<4>
// CHECK:       memref.store %[[RES]], %[[PRIV:.*]][] : memref<!fir.logical<4>>
// CHECK:       acc.atomic.update %{{.*}} : memref<!fir.logical<4>> {
// CHECK-NEXT:  ^bb0(%[[ARG:.*]]: !fir.logical<4>):
// CHECK-NEXT:    %[[COMB:.*]] = fir.logical_and %[[RES]], %[[ARG]] : !fir.logical<4>
// CHECK-NEXT:    acc.yield %[[COMB]] : !fir.logical<4>
// CHECK-NEXT:  }

func.func @logical_land_reduction(%dest: memref<!fir.logical<4>>, %arr: memref<128x!fir.logical<4>>) {
  %c4 = arith.constant 4 : index
  %c128 = arith.constant 128 : index
  %bx = acc.par_width %c4 par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c128 par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%kbx = %bx, %ktx = %tx) ins(%d = %dest, %a = %arr) : (memref<!fir.logical<4>>, memref<128x!fir.logical<4>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c128_0 = arith.constant 128 : index
    %true = arith.constant true
    %init = fir.convert %true : (i1) -> !fir.logical<4>
    %slot = memref.alloca() : memref<!fir.logical<4>>
    scf.parallel (%bx_iv) = (%c0) to (%kbx) step (%c1) {
      scf.parallel (%tx_iv) = (%c0) to (%ktx) step (%c1) {
        %inner = scf.parallel (%i) = (%tx_iv) to (%c128_0) step (%ktx) init (%init) -> !fir.logical<4> {
          %v = memref.load %a[%i] : memref<128x!fir.logical<4>>
          scf.reduce(%v : !fir.logical<4>) {
          ^bb0(%lhs: !fir.logical<4>, %rhs: !fir.logical<4>):
            %c = fir.logical_and %lhs, %rhs : !fir.logical<4>
            scf.reduce.return %c : !fir.logical<4>
          }
        } {acc.par_dims = #acc<par_dims[sequential]>}
        acc.reduction_accumulate %inner to %slot <land> par_dims(#acc<par_dims[block_x, thread_x]>) : !fir.logical<4> -> memref<!fir.logical<4>>
        scf.reduce
      } {acc.par_dims = #acc<par_dims[thread_x]>}
      scf.reduce
    } {acc.par_dims = #acc<par_dims[block_x]>}
    acc.predicate_region {
      acc.reduction_combine %slot into %d <land> par_dims(#acc<par_dims[block_x, thread_x]>) : memref<!fir.logical<4>>
    }
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// -----

// CHECK-LABEL: func.func @logical_lor_reduction
// CHECK:       gpu.launch
// CHECK:       %[[B:.*]] = fir.convert %{{.*}} : (!fir.logical<4>) -> i1
// CHECK:       %[[RED:.*]] = gpu.all_reduce or %[[B]] uniform {
// CHECK:       } {acc.par_dims = #acc<par_dims[block_x, thread_x]>} : (i1) -> i1
// CHECK:       %[[RES:.*]] = fir.convert %[[RED]] : (i1) -> !fir.logical<4>
// CHECK:       acc.atomic.update %{{.*}} : memref<!fir.logical<4>> {
// CHECK-NEXT:  ^bb0(%[[ARG:.*]]: !fir.logical<4>):
// CHECK-NEXT:    %[[COMB:.*]] = fir.logical_or %[[RES]], %[[ARG]] : !fir.logical<4>
// CHECK-NEXT:    acc.yield %[[COMB]] : !fir.logical<4>
// CHECK-NEXT:  }

func.func @logical_lor_reduction(%dest: memref<!fir.logical<4>>, %arr: memref<128x!fir.logical<4>>) {
  %c4 = arith.constant 4 : index
  %c128 = arith.constant 128 : index
  %bx = acc.par_width %c4 par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c128 par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%kbx = %bx, %ktx = %tx) ins(%d = %dest, %a = %arr) : (memref<!fir.logical<4>>, memref<128x!fir.logical<4>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c128_0 = arith.constant 128 : index
    %false = arith.constant false
    %init = fir.convert %false : (i1) -> !fir.logical<4>
    %slot = memref.alloca() : memref<!fir.logical<4>>
    scf.parallel (%bx_iv) = (%c0) to (%kbx) step (%c1) {
      scf.parallel (%tx_iv) = (%c0) to (%ktx) step (%c1) {
        %inner = scf.parallel (%i) = (%tx_iv) to (%c128_0) step (%ktx) init (%init) -> !fir.logical<4> {
          %v = memref.load %a[%i] : memref<128x!fir.logical<4>>
          scf.reduce(%v : !fir.logical<4>) {
          ^bb0(%lhs: !fir.logical<4>, %rhs: !fir.logical<4>):
            %c = fir.logical_or %lhs, %rhs : !fir.logical<4>
            scf.reduce.return %c : !fir.logical<4>
          }
        } {acc.par_dims = #acc<par_dims[sequential]>}
        acc.reduction_accumulate %inner to %slot <lor> par_dims(#acc<par_dims[block_x, thread_x]>) : !fir.logical<4> -> memref<!fir.logical<4>>
        scf.reduce
      } {acc.par_dims = #acc<par_dims[thread_x]>}
      scf.reduce
    } {acc.par_dims = #acc<par_dims[block_x]>}
    acc.predicate_region {
      acc.reduction_combine %slot into %d <lor> par_dims(#acc<par_dims[block_x, thread_x]>) : memref<!fir.logical<4>>
    }
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// -----

// CHECK-LABEL: func.func @logical_neqv_reduction
// CHECK:       gpu.launch
// CHECK:       %[[B:.*]] = fir.convert %{{.*}} : (!fir.logical<4>) -> i1
// CHECK:       %[[RED:.*]] = gpu.all_reduce xor %[[B]] uniform {
// CHECK:       } {acc.par_dims = #acc<par_dims[block_x, thread_x]>} : (i1) -> i1
// CHECK:       %[[RES:.*]] = fir.convert %[[RED]] : (i1) -> !fir.logical<4>
// CHECK:       acc.atomic.update %{{.*}} : memref<!fir.logical<4>> {
// CHECK-NEXT:  ^bb0(%[[ARG:.*]]: !fir.logical<4>):
// CHECK-NEXT:    %[[COMB:.*]] = fir.neqv %[[RES]], %[[ARG]] : !fir.logical<4>
// CHECK-NEXT:    acc.yield %[[COMB]] : !fir.logical<4>
// CHECK-NEXT:  }

func.func @logical_neqv_reduction(%dest: memref<!fir.logical<4>>, %arr: memref<128x!fir.logical<4>>) {
  %c4 = arith.constant 4 : index
  %c128 = arith.constant 128 : index
  %bx = acc.par_width %c4 par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c128 par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%kbx = %bx, %ktx = %tx) ins(%d = %dest, %a = %arr) : (memref<!fir.logical<4>>, memref<128x!fir.logical<4>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c128_0 = arith.constant 128 : index
    %false = arith.constant false
    %init = fir.convert %false : (i1) -> !fir.logical<4>
    %slot = memref.alloca() : memref<!fir.logical<4>>
    scf.parallel (%bx_iv) = (%c0) to (%kbx) step (%c1) {
      scf.parallel (%tx_iv) = (%c0) to (%ktx) step (%c1) {
        %inner = scf.parallel (%i) = (%tx_iv) to (%c128_0) step (%ktx) init (%init) -> !fir.logical<4> {
          %v = memref.load %a[%i] : memref<128x!fir.logical<4>>
          scf.reduce(%v : !fir.logical<4>) {
          ^bb0(%lhs: !fir.logical<4>, %rhs: !fir.logical<4>):
            %c = fir.neqv %lhs, %rhs : !fir.logical<4>
            scf.reduce.return %c : !fir.logical<4>
          }
        } {acc.par_dims = #acc<par_dims[sequential]>}
        acc.reduction_accumulate %inner to %slot <neqv> par_dims(#acc<par_dims[block_x, thread_x]>) : !fir.logical<4> -> memref<!fir.logical<4>>
        scf.reduce
      } {acc.par_dims = #acc<par_dims[thread_x]>}
      scf.reduce
    } {acc.par_dims = #acc<par_dims[block_x]>}
    acc.predicate_region {
      acc.reduction_combine %slot into %d <neqv> par_dims(#acc<par_dims[block_x, thread_x]>) : memref<!fir.logical<4>>
    }
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// -----

// CHECK-LABEL: func.func @logical_eqv_reduction
// CHECK:       gpu.launch
// CHECK:       %[[B:.*]] = fir.convert %{{.*}} : (!fir.logical<4>) -> i1
// CHECK:       %[[T1:.*]] = arith.constant true
// CHECK:       %[[NB:.*]] = arith.xori %[[B]], %[[T1]] : i1
// CHECK:       %[[RED:.*]] = gpu.all_reduce xor %[[NB]] uniform {
// CHECK:       } {acc.par_dims = #acc<par_dims[block_x, thread_x]>} : (i1) -> i1
// CHECK:       %[[T2:.*]] = arith.constant true
// CHECK:       %[[NRED:.*]] = arith.xori %[[RED]], %[[T2]] : i1
// CHECK:       %[[RES:.*]] = fir.convert %[[NRED]] : (i1) -> !fir.logical<4>
// CHECK:       acc.atomic.update %{{.*}} : memref<!fir.logical<4>> {
// CHECK-NEXT:  ^bb0(%[[ARG:.*]]: !fir.logical<4>):
// CHECK-NEXT:    %[[COMB:.*]] = fir.eqv %[[RES]], %[[ARG]] : !fir.logical<4>
// CHECK-NEXT:    acc.yield %[[COMB]] : !fir.logical<4>
// CHECK-NEXT:  }

func.func @logical_eqv_reduction(%dest: memref<!fir.logical<4>>, %arr: memref<128x!fir.logical<4>>) {
  %c4 = arith.constant 4 : index
  %c128 = arith.constant 128 : index
  %bx = acc.par_width %c4 par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c128 par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%kbx = %bx, %ktx = %tx) ins(%d = %dest, %a = %arr) : (memref<!fir.logical<4>>, memref<128x!fir.logical<4>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c128_0 = arith.constant 128 : index
    %true = arith.constant true
    %init = fir.convert %true : (i1) -> !fir.logical<4>
    %slot = memref.alloca() : memref<!fir.logical<4>>
    scf.parallel (%bx_iv) = (%c0) to (%kbx) step (%c1) {
      scf.parallel (%tx_iv) = (%c0) to (%ktx) step (%c1) {
        %inner = scf.parallel (%i) = (%tx_iv) to (%c128_0) step (%ktx) init (%init) -> !fir.logical<4> {
          %v = memref.load %a[%i] : memref<128x!fir.logical<4>>
          scf.reduce(%v : !fir.logical<4>) {
          ^bb0(%lhs: !fir.logical<4>, %rhs: !fir.logical<4>):
            %c = fir.eqv %lhs, %rhs : !fir.logical<4>
            scf.reduce.return %c : !fir.logical<4>
          }
        } {acc.par_dims = #acc<par_dims[sequential]>}
        acc.reduction_accumulate %inner to %slot <eqv> par_dims(#acc<par_dims[block_x, thread_x]>) : !fir.logical<4> -> memref<!fir.logical<4>>
        scf.reduce
      } {acc.par_dims = #acc<par_dims[thread_x]>}
      scf.reduce
    } {acc.par_dims = #acc<par_dims[block_x]>}
    acc.predicate_region {
      acc.reduction_combine %slot into %d <eqv> par_dims(#acc<par_dims[block_x, thread_x]>) : memref<!fir.logical<4>>
    }
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// -----

// Single-block (thread_x only) reduction on !fir.logical<8>: combine into
// destination uses a plain load + fir.eqv + store instead of acc.atomic.update.

// CHECK-LABEL: func.func @logical8_eqv_single_block
// CHECK:       gpu.launch
// CHECK:       %[[B:.*]] = fir.convert %{{.*}} : (!fir.logical<8>) -> i1
// CHECK:       %[[T1:.*]] = arith.constant true
// CHECK:       %[[NB:.*]] = arith.xori %[[B]], %[[T1]] : i1
// CHECK:       %[[RED:.*]] = gpu.all_reduce xor %[[NB]] uniform {
// CHECK:       } {acc.par_dims = #acc<par_dims[thread_x]>} : (i1) -> i1
// CHECK:       %[[T2:.*]] = arith.constant true
// CHECK:       %[[NRED:.*]] = arith.xori %[[RED]], %[[T2]] : i1
// CHECK:       %[[RES:.*]] = fir.convert %[[NRED]] : (i1) -> !fir.logical<8>
// CHECK-NOT:   acc.atomic.update
// CHECK:       %[[SRC:.*]] = memref.load %{{.*}}[] : memref<!fir.logical<8>>
// CHECK:       %[[DST:.*]] = memref.load %{{.*}}[] : memref<!fir.logical<8>>
// CHECK:       %[[COMB:.*]] = fir.eqv %[[SRC]], %[[DST]] : !fir.logical<8>
// CHECK:       memref.store %[[COMB]], %{{.*}}[] : memref<!fir.logical<8>>

func.func @logical8_eqv_single_block(%dest: memref<!fir.logical<8>>, %arr: memref<128x!fir.logical<8>>) {
  %c1_0 = arith.constant 1 : index
  %c128 = arith.constant 128 : index
  %bx = acc.par_width %c1_0 par_dim(#acc.par_dim<block_x>)
  %tx = acc.par_width %c128 par_dim(#acc.par_dim<thread_x>)
  acc.compute_region launch(%kbx = %bx, %ktx = %tx) ins(%d = %dest, %a = %arr) : (memref<!fir.logical<8>>, memref<128x!fir.logical<8>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c128_0 = arith.constant 128 : index
    %true = arith.constant true
    %init = fir.convert %true : (i1) -> !fir.logical<8>
    %slot = memref.alloca() : memref<!fir.logical<8>>
    scf.parallel (%tx_iv) = (%c0) to (%ktx) step (%c1) {
      %inner = scf.parallel (%i) = (%tx_iv) to (%c128_0) step (%ktx) init (%init) -> !fir.logical<8> {
        %v = memref.load %a[%i] : memref<128x!fir.logical<8>>
        scf.reduce(%v : !fir.logical<8>) {
        ^bb0(%lhs: !fir.logical<8>, %rhs: !fir.logical<8>):
          %c = fir.eqv %lhs, %rhs : !fir.logical<8>
          scf.reduce.return %c : !fir.logical<8>
        }
      } {acc.par_dims = #acc<par_dims[sequential]>}
      acc.reduction_accumulate %inner to %slot <eqv> par_dims(#acc<par_dims[thread_x]>) : !fir.logical<8> -> memref<!fir.logical<8>>
      scf.reduce
    } {acc.par_dims = #acc<par_dims[thread_x]>}
    acc.predicate_region {
      acc.reduction_combine %slot into %d <eqv> par_dims(#acc<par_dims[thread_x]>) : memref<!fir.logical<8>>
    }
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}
