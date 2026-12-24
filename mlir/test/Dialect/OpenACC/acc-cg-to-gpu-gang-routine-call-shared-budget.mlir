// RUN: mlir-opt %s --pass-pipeline="builtin.module(acc-routine-slot-analysis,func.func(acc-cg-to-gpu{max-workgroup-shared-memory=300}))" | FileCheck %s
// RUN: mlir-opt %s --pass-pipeline="builtin.module(acc-routine-slot-analysis,func.func(acc-cg-to-gpu{max-workgroup-shared-memory=2100}))" | FileCheck %s --check-prefix=WIDE
// RUN: mlir-opt %s --pass-pipeline="builtin.module(acc-routine-slot-analysis,func.func(acc-cg-to-gpu{max-workgroup-shared-memory=350}))" | FileCheck %s --check-prefix=MID
// RUN: mlir-opt %s --pass-pipeline="builtin.module(acc-routine-slot-analysis,gpu.module(gpu.func(acc-cg-to-gpu{device-type=nvidia})),func.func(acc-cg-to-gpu{max-workgroup-shared-memory=300}))" | FileCheck %s
// RUN: mlir-opt %s --pass-pipeline="builtin.module(acc-routine-slot-analysis,gpu.module(gpu.func(acc-cg-to-gpu{device-type=nvidia})),func.func(acc-cg-to-gpu{max-workgroup-shared-memory=2100}))" | FileCheck %s --check-prefix=WIDE
// RUN: mlir-opt %s --pass-pipeline="builtin.module(gpu.module(gpu.func(acc-cg-to-gpu{device-type=nvidia})),func.func(acc-cg-to-gpu{max-workgroup-shared-memory=2100}))" | FileCheck %s --check-prefix=NOINFO

// A gang routine may place up to 256 bytes of its privates in workgroup slots
// of its own, and a vector routine 64 bytes for each of 32 ThreadY rows, so a
// kernel calling one reserves that much of its shared memory budget. With a
// 300-byte budget, a 128-byte gang private fits next to neither; with 2100
// bytes, it fits next to the gang routine only. The slots of routines called
// by a routine defined in this module are reserved as well.
//
// A routine whose device copy is in this module reserves what that copy uses:
// nothing without slot privates, and 16 bytes for each of 32 rows for one f64
// of a vector routine. acc-routine-slot-analysis finds that out before the
// functions are lowered, which may happen at the same time. Without it
// (NOINFO), what a call reaches is not known, so a region with a call places
// no private in shared memory.

func.func private @gang_routine() attributes {acc.routine_info = #acc.routine_info<[@acc_routine_gang]>}
acc.routine @acc_routine_gang func(@gang_routine) gang
func.func private @vector_routine() attributes {acc.routine_info = #acc.routine_info<[@acc_routine_vector]>}
acc.routine @acc_routine_vector func(@vector_routine) vector
func.func @worker_routine() attributes {acc.routine_info = #acc.routine_info<[@acc_routine_worker]>} {
  func.call @vector_routine() : () -> ()
  return
}
acc.routine @acc_routine_worker func(@worker_routine) worker

// CHECK-LABEL: func.func @gang_private_without_call
// CHECK:         gpu.launch
// CHECK:           acc.gpu_shared_memory

func.func @gang_private_without_call(%arg0: memref<32xi32>) {
  %c32_pw = arith.constant 32 : index
  %c1_pw = arith.constant 1 : index
  %par_bx = acc.par_width %c32_pw par_dim(#acc.par_dim<block_x>)
  %par_ty = acc.par_width %c1_pw par_dim(#acc.par_dim<thread_y>)
  %par_tx = acc.par_width %c32_pw par_dim(#acc.par_dim<thread_x>)
  acc.kernel_environment {
    %priv = acc.privatize : () -> !acc.private_type<memref<32xi32>>
    acc.compute_region launch(%grid = %par_bx, %worker = %par_ty, %block = %par_tx)
        ins(%arr = %arg0, %arg10 = %priv)
        : (memref<32xi32>, !acc.private_type<memref<32xi32>>) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c32 = arith.constant 32 : index
      // Outer gang-redundant loop: sequential over all blocks.
      scf.parallel (%ni) = (%c0) to (%c4) step (%c1) {
        // Partitioned gang: block_x wrapping a sequential grid-stride remainder.
        scf.parallel (%g) = (%c0) to (%grid) step (%c1) {
          scf.parallel (%grem) = (%g) to (%c32) step (%grid) {
            %work = acc.private_local %arg10
                : (!acc.private_type<memref<32xi32>>) -> memref<32xi32>
            scf.parallel (%v) = (%c0) to (%block) step (%c1) {
              %ld = memref.load %arr[%v] : memref<32xi32>
              memref.store %ld, %work[%v] : memref<32xi32>
              scf.reduce
            } {acc.par_dims = #acc<par_dims[thread_x]>}
            scf.parallel (%v2) = (%c0) to (%block) step (%c1) {
              %val = memref.load %work[%v2] : memref<32xi32>
              memref.store %val, %arr[%v2] : memref<32xi32>
              scf.reduce
            } {acc.par_dims = #acc<par_dims[thread_x]>}
            scf.reduce
          } {acc.par_dims = #acc<par_dims[sequential]>}
          scf.reduce
        } {acc.par_dims = #acc<par_dims[block_x]>}
        scf.reduce
      } {acc.par_dims = #acc<par_dims[sequential]>,
         acc.gpu_block_redundant = #acc.gpu_block_redundant}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

// CHECK-LABEL: func.func @gang_private_with_gang_routine_call
// CHECK:         gpu.launch
// CHECK-NOT:       acc.gpu_shared_memory
// CHECK:           func.call @gang_routine
// CHECK-NOT:       acc.gpu_shared_memory
// CHECK:         return

// WIDE-LABEL: func.func @gang_private_with_gang_routine_call
// WIDE:         gpu.launch
// WIDE:           acc.gpu_shared_memory

func.func @gang_private_with_gang_routine_call(%arg0: memref<32xi32>) {
  %c32_pw = arith.constant 32 : index
  %c1_pw = arith.constant 1 : index
  %par_bx = acc.par_width %c32_pw par_dim(#acc.par_dim<block_x>)
  %par_ty = acc.par_width %c1_pw par_dim(#acc.par_dim<thread_y>)
  %par_tx = acc.par_width %c32_pw par_dim(#acc.par_dim<thread_x>)
  acc.kernel_environment {
    %priv = acc.privatize : () -> !acc.private_type<memref<32xi32>>
    acc.compute_region launch(%grid = %par_bx, %worker = %par_ty, %block = %par_tx)
        ins(%arr = %arg0, %arg10 = %priv)
        : (memref<32xi32>, !acc.private_type<memref<32xi32>>) {
      func.call @gang_routine() : () -> ()
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c32 = arith.constant 32 : index
      // Outer gang-redundant loop: sequential over all blocks.
      scf.parallel (%ni) = (%c0) to (%c4) step (%c1) {
        // Partitioned gang: block_x wrapping a sequential grid-stride remainder.
        scf.parallel (%g) = (%c0) to (%grid) step (%c1) {
          scf.parallel (%grem) = (%g) to (%c32) step (%grid) {
            %work = acc.private_local %arg10
                : (!acc.private_type<memref<32xi32>>) -> memref<32xi32>
            scf.parallel (%v) = (%c0) to (%block) step (%c1) {
              %ld = memref.load %arr[%v] : memref<32xi32>
              memref.store %ld, %work[%v] : memref<32xi32>
              scf.reduce
            } {acc.par_dims = #acc<par_dims[thread_x]>}
            scf.parallel (%v2) = (%c0) to (%block) step (%c1) {
              %val = memref.load %work[%v2] : memref<32xi32>
              memref.store %val, %arr[%v2] : memref<32xi32>
              scf.reduce
            } {acc.par_dims = #acc<par_dims[thread_x]>}
            scf.reduce
          } {acc.par_dims = #acc<par_dims[sequential]>}
          scf.reduce
        } {acc.par_dims = #acc<par_dims[block_x]>}
        scf.reduce
      } {acc.par_dims = #acc<par_dims[sequential]>,
         acc.gpu_block_redundant = #acc.gpu_block_redundant}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

// CHECK-LABEL: func.func @gang_private_with_vector_routine_call
// CHECK-NOT:       acc.gpu_shared_memory
// CHECK:         return

// WIDE-LABEL: func.func @gang_private_with_vector_routine_call
// WIDE:         gpu.launch
// WIDE-NOT:       acc.gpu_shared_memory
// WIDE:           func.call @vector_routine
// WIDE-NOT:       acc.gpu_shared_memory
// WIDE:         return

func.func @gang_private_with_vector_routine_call(%arg0: memref<32xi32>) {
  %c32_pw = arith.constant 32 : index
  %c1_pw = arith.constant 1 : index
  %par_bx = acc.par_width %c32_pw par_dim(#acc.par_dim<block_x>)
  %par_ty = acc.par_width %c1_pw par_dim(#acc.par_dim<thread_y>)
  %par_tx = acc.par_width %c32_pw par_dim(#acc.par_dim<thread_x>)
  acc.kernel_environment {
    %priv = acc.privatize : () -> !acc.private_type<memref<32xi32>>
    acc.compute_region launch(%grid = %par_bx, %worker = %par_ty, %block = %par_tx)
        ins(%arr = %arg0, %arg10 = %priv)
        : (memref<32xi32>, !acc.private_type<memref<32xi32>>) {
      func.call @vector_routine() : () -> ()
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c32 = arith.constant 32 : index
      // Outer gang-redundant loop: sequential over all blocks.
      scf.parallel (%ni) = (%c0) to (%c4) step (%c1) {
        // Partitioned gang: block_x wrapping a sequential grid-stride remainder.
        scf.parallel (%g) = (%c0) to (%grid) step (%c1) {
          scf.parallel (%grem) = (%g) to (%c32) step (%grid) {
            %work = acc.private_local %arg10
                : (!acc.private_type<memref<32xi32>>) -> memref<32xi32>
            scf.parallel (%v) = (%c0) to (%block) step (%c1) {
              %ld = memref.load %arr[%v] : memref<32xi32>
              memref.store %ld, %work[%v] : memref<32xi32>
              scf.reduce
            } {acc.par_dims = #acc<par_dims[thread_x]>}
            scf.parallel (%v2) = (%c0) to (%block) step (%c1) {
              %val = memref.load %work[%v2] : memref<32xi32>
              memref.store %val, %arr[%v2] : memref<32xi32>
              scf.reduce
            } {acc.par_dims = #acc<par_dims[thread_x]>}
            scf.reduce
          } {acc.par_dims = #acc<par_dims[sequential]>}
          scf.reduce
        } {acc.par_dims = #acc<par_dims[block_x]>}
        scf.reduce
      } {acc.par_dims = #acc<par_dims[sequential]>,
         acc.gpu_block_redundant = #acc.gpu_block_redundant}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

// WIDE-LABEL: func.func @gang_private_with_worker_routine_call
// WIDE:         gpu.launch
// WIDE-NOT:       acc.gpu_shared_memory
// WIDE:           func.call @worker_routine
// WIDE-NOT:       acc.gpu_shared_memory
// WIDE:         return

// NOINFO-LABEL: func.func @gang_private_without_call
// NOINFO:         gpu.launch
// NOINFO:           acc.gpu_shared_memory

// NOINFO-LABEL: func.func @gang_private_with_worker_routine_call
// NOINFO:         gpu.launch
// NOINFO-NOT:       acc.gpu_shared_memory
// NOINFO:         return

func.func @gang_private_with_worker_routine_call(%arg0: memref<32xi32>) {
  %c32_pw = arith.constant 32 : index
  %c1_pw = arith.constant 1 : index
  %par_bx = acc.par_width %c32_pw par_dim(#acc.par_dim<block_x>)
  %par_ty = acc.par_width %c1_pw par_dim(#acc.par_dim<thread_y>)
  %par_tx = acc.par_width %c32_pw par_dim(#acc.par_dim<thread_x>)
  acc.kernel_environment {
    %priv = acc.privatize : () -> !acc.private_type<memref<32xi32>>
    acc.compute_region launch(%grid = %par_bx, %worker = %par_ty, %block = %par_tx)
        ins(%arr = %arg0, %arg10 = %priv)
        : (memref<32xi32>, !acc.private_type<memref<32xi32>>) {
      func.call @worker_routine() : () -> ()
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c32 = arith.constant 32 : index
      // Outer gang-redundant loop: sequential over all blocks.
      scf.parallel (%ni) = (%c0) to (%c4) step (%c1) {
        // Partitioned gang: block_x wrapping a sequential grid-stride remainder.
        scf.parallel (%g) = (%c0) to (%grid) step (%c1) {
          scf.parallel (%grem) = (%g) to (%c32) step (%grid) {
            %work = acc.private_local %arg10
                : (!acc.private_type<memref<32xi32>>) -> memref<32xi32>
            scf.parallel (%v) = (%c0) to (%block) step (%c1) {
              %ld = memref.load %arr[%v] : memref<32xi32>
              memref.store %ld, %work[%v] : memref<32xi32>
              scf.reduce
            } {acc.par_dims = #acc<par_dims[thread_x]>}
            scf.parallel (%v2) = (%c0) to (%block) step (%c1) {
              %val = memref.load %work[%v2] : memref<32xi32>
              memref.store %val, %arr[%v2] : memref<32xi32>
              scf.reduce
            } {acc.par_dims = #acc<par_dims[thread_x]>}
            scf.reduce
          } {acc.par_dims = #acc<par_dims[sequential]>}
          scf.reduce
        } {acc.par_dims = #acc<par_dims[block_x]>}
        scf.reduce
      } {acc.par_dims = #acc<par_dims[sequential]>,
         acc.gpu_block_redundant = #acc.gpu_block_redundant}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

func.func private @vector_slotless() attributes {acc.routine_info = #acc.routine_info<[@acc_routine_vector_slotless]>}
acc.routine @acc_routine_vector_slotless func(@vector_slotless) vector
func.func private @vector_f64() attributes {acc.routine_info = #acc.routine_info<[@acc_routine_vector_f64]>}
acc.routine @acc_routine_vector_f64 func(@vector_f64) vector

// CHECK-LABEL: func.func @gang_private_with_slotless_routine_call
// CHECK:         gpu.launch
// CHECK:           acc.gpu_shared_memory

// WIDE-LABEL: func.func @gang_private_with_slotless_routine_call
// WIDE:         gpu.launch
// WIDE:           acc.gpu_shared_memory

// NOINFO-LABEL: func.func @gang_private_with_slotless_routine_call
// NOINFO:         gpu.launch
// NOINFO-NOT:       acc.gpu_shared_memory
// NOINFO:         return

func.func @gang_private_with_slotless_routine_call(%arg0: memref<32xi32>) {
  %c32_pw = arith.constant 32 : index
  %c1_pw = arith.constant 1 : index
  %par_bx = acc.par_width %c32_pw par_dim(#acc.par_dim<block_x>)
  %par_ty = acc.par_width %c1_pw par_dim(#acc.par_dim<thread_y>)
  %par_tx = acc.par_width %c32_pw par_dim(#acc.par_dim<thread_x>)
  acc.kernel_environment {
    %priv = acc.privatize : () -> !acc.private_type<memref<32xi32>>
    acc.compute_region launch(%grid = %par_bx, %worker = %par_ty, %block = %par_tx)
        ins(%arr = %arg0, %arg10 = %priv)
        : (memref<32xi32>, !acc.private_type<memref<32xi32>>) {
      func.call @vector_slotless() : () -> ()
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c32 = arith.constant 32 : index
      // Outer gang-redundant loop: sequential over all blocks.
      scf.parallel (%ni) = (%c0) to (%c4) step (%c1) {
        // Partitioned gang: block_x wrapping a sequential grid-stride remainder.
        scf.parallel (%g) = (%c0) to (%grid) step (%c1) {
          scf.parallel (%grem) = (%g) to (%c32) step (%grid) {
            %work = acc.private_local %arg10
                : (!acc.private_type<memref<32xi32>>) -> memref<32xi32>
            scf.parallel (%v) = (%c0) to (%block) step (%c1) {
              %ld = memref.load %arr[%v] : memref<32xi32>
              memref.store %ld, %work[%v] : memref<32xi32>
              scf.reduce
            } {acc.par_dims = #acc<par_dims[thread_x]>}
            scf.parallel (%v2) = (%c0) to (%block) step (%c1) {
              %val = memref.load %work[%v2] : memref<32xi32>
              memref.store %val, %arr[%v2] : memref<32xi32>
              scf.reduce
            } {acc.par_dims = #acc<par_dims[thread_x]>}
            scf.reduce
          } {acc.par_dims = #acc<par_dims[sequential]>}
          scf.reduce
        } {acc.par_dims = #acc<par_dims[block_x]>}
        scf.reduce
      } {acc.par_dims = #acc<par_dims[sequential]>,
         acc.gpu_block_redundant = #acc.gpu_block_redundant}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

// CHECK-LABEL: func.func @gang_private_with_f64_routine_call
// CHECK-NOT:       acc.gpu_shared_memory
// CHECK:         return

// WIDE-LABEL: func.func @gang_private_with_f64_routine_call
// WIDE:         gpu.launch
// WIDE:           acc.gpu_shared_memory

// NOINFO-LABEL: func.func @gang_private_with_f64_routine_call
// NOINFO:         gpu.launch
// NOINFO-NOT:       acc.gpu_shared_memory
// NOINFO:         return

func.func @gang_private_with_f64_routine_call(%arg0: memref<32xi32>) {
  %c32_pw = arith.constant 32 : index
  %c1_pw = arith.constant 1 : index
  %par_bx = acc.par_width %c32_pw par_dim(#acc.par_dim<block_x>)
  %par_ty = acc.par_width %c1_pw par_dim(#acc.par_dim<thread_y>)
  %par_tx = acc.par_width %c32_pw par_dim(#acc.par_dim<thread_x>)
  acc.kernel_environment {
    %priv = acc.privatize : () -> !acc.private_type<memref<32xi32>>
    acc.compute_region launch(%grid = %par_bx, %worker = %par_ty, %block = %par_tx)
        ins(%arr = %arg0, %arg10 = %priv)
        : (memref<32xi32>, !acc.private_type<memref<32xi32>>) {
      func.call @vector_f64() : () -> ()
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c32 = arith.constant 32 : index
      // Outer gang-redundant loop: sequential over all blocks.
      scf.parallel (%ni) = (%c0) to (%c4) step (%c1) {
        // Partitioned gang: block_x wrapping a sequential grid-stride remainder.
        scf.parallel (%g) = (%c0) to (%grid) step (%c1) {
          scf.parallel (%grem) = (%g) to (%c32) step (%grid) {
            %work = acc.private_local %arg10
                : (!acc.private_type<memref<32xi32>>) -> memref<32xi32>
            scf.parallel (%v) = (%c0) to (%block) step (%c1) {
              %ld = memref.load %arr[%v] : memref<32xi32>
              memref.store %ld, %work[%v] : memref<32xi32>
              scf.reduce
            } {acc.par_dims = #acc<par_dims[thread_x]>}
            scf.parallel (%v2) = (%c0) to (%block) step (%c1) {
              %val = memref.load %work[%v2] : memref<32xi32>
              memref.store %val, %arr[%v2] : memref<32xi32>
              scf.reduce
            } {acc.par_dims = #acc<par_dims[thread_x]>}
            scf.reduce
          } {acc.par_dims = #acc<par_dims[sequential]>}
          scf.reduce
        } {acc.par_dims = #acc<par_dims[block_x]>}
        scf.reduce
      } {acc.par_dims = #acc<par_dims[sequential]>,
         acc.gpu_block_redundant = #acc.gpu_block_redundant}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

func.func private @vector_via() attributes {acc.routine_info = #acc.routine_info<[@acc_routine_vector_via]>}
acc.routine @acc_routine_vector_via func(@vector_via) vector
acc.routine @acc_routine_vector_dev func(@vector_dev) vector
func.func private @gang_two() attributes {acc.routine_info = #acc.routine_info<[@acc_routine_gang_two]>}
acc.routine @acc_routine_gang_two func(@gang_two) gang

// The device copy of @vector_via has no slot, but calls @vector_dev, which
// has a device copy only.

// CHECK-LABEL: func.func @gang_private_with_via_routine_call
// CHECK-NOT:       acc.gpu_shared_memory
// CHECK:         return

// WIDE-LABEL: func.func @gang_private_with_via_routine_call
// WIDE:         gpu.launch
// WIDE:           acc.gpu_shared_memory

func.func @gang_private_with_via_routine_call(%arg0: memref<32xi32>) {
  %c32_pw = arith.constant 32 : index
  %c1_pw = arith.constant 1 : index
  %par_bx = acc.par_width %c32_pw par_dim(#acc.par_dim<block_x>)
  %par_ty = acc.par_width %c1_pw par_dim(#acc.par_dim<thread_y>)
  %par_tx = acc.par_width %c32_pw par_dim(#acc.par_dim<thread_x>)
  acc.kernel_environment {
    %priv = acc.privatize : () -> !acc.private_type<memref<32xi32>>
    acc.compute_region launch(%grid = %par_bx, %worker = %par_ty, %block = %par_tx)
        ins(%arr = %arg0, %arg10 = %priv)
        : (memref<32xi32>, !acc.private_type<memref<32xi32>>) {
      func.call @vector_via() : () -> ()
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c32 = arith.constant 32 : index
      // Outer gang-redundant loop: sequential over all blocks.
      scf.parallel (%ni) = (%c0) to (%c4) step (%c1) {
        // Partitioned gang: block_x wrapping a sequential grid-stride remainder.
        scf.parallel (%g) = (%c0) to (%grid) step (%c1) {
          scf.parallel (%grem) = (%g) to (%c32) step (%grid) {
            %work = acc.private_local %arg10
                : (!acc.private_type<memref<32xi32>>) -> memref<32xi32>
            scf.parallel (%v) = (%c0) to (%block) step (%c1) {
              %ld = memref.load %arr[%v] : memref<32xi32>
              memref.store %ld, %work[%v] : memref<32xi32>
              scf.reduce
            } {acc.par_dims = #acc<par_dims[thread_x]>}
            scf.parallel (%v2) = (%c0) to (%block) step (%c1) {
              %val = memref.load %work[%v2] : memref<32xi32>
              memref.store %val, %arr[%v2] : memref<32xi32>
              scf.reduce
            } {acc.par_dims = #acc<par_dims[thread_x]>}
            scf.reduce
          } {acc.par_dims = #acc<par_dims[sequential]>}
          scf.reduce
        } {acc.par_dims = #acc<par_dims[block_x]>}
        scf.reduce
      } {acc.par_dims = #acc<par_dims[sequential]>,
         acc.gpu_block_redundant = #acc.gpu_block_redundant}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

// The 200-byte private of @gang_two takes a slot and the 104-byte one does not
// fit next to it. Which of them lowering places is not known here, so the
// 256-byte cap is reserved: 128 more bytes do not fit in 350.

// MID-LABEL: func.func @gang_private_with_two_private_routine_call
// MID-NOT:       acc.gpu_shared_memory
// MID:         return

// WIDE-LABEL: func.func @gang_private_with_two_private_routine_call
// WIDE:         gpu.launch
// WIDE:           acc.gpu_shared_memory

func.func @gang_private_with_two_private_routine_call(%arg0: memref<32xi32>) {
  %c32_pw = arith.constant 32 : index
  %c1_pw = arith.constant 1 : index
  %par_bx = acc.par_width %c32_pw par_dim(#acc.par_dim<block_x>)
  %par_ty = acc.par_width %c1_pw par_dim(#acc.par_dim<thread_y>)
  %par_tx = acc.par_width %c32_pw par_dim(#acc.par_dim<thread_x>)
  acc.kernel_environment {
    %priv = acc.privatize : () -> !acc.private_type<memref<32xi32>>
    acc.compute_region launch(%grid = %par_bx, %worker = %par_ty, %block = %par_tx)
        ins(%arr = %arg0, %arg10 = %priv)
        : (memref<32xi32>, !acc.private_type<memref<32xi32>>) {
      func.call @gang_two() : () -> ()
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c32 = arith.constant 32 : index
      // Outer gang-redundant loop: sequential over all blocks.
      scf.parallel (%ni) = (%c0) to (%c4) step (%c1) {
        // Partitioned gang: block_x wrapping a sequential grid-stride remainder.
        scf.parallel (%g) = (%c0) to (%grid) step (%c1) {
          scf.parallel (%grem) = (%g) to (%c32) step (%grid) {
            %work = acc.private_local %arg10
                : (!acc.private_type<memref<32xi32>>) -> memref<32xi32>
            scf.parallel (%v) = (%c0) to (%block) step (%c1) {
              %ld = memref.load %arr[%v] : memref<32xi32>
              memref.store %ld, %work[%v] : memref<32xi32>
              scf.reduce
            } {acc.par_dims = #acc<par_dims[thread_x]>}
            scf.parallel (%v2) = (%c0) to (%block) step (%c1) {
              %val = memref.load %work[%v2] : memref<32xi32>
              memref.store %val, %arr[%v2] : memref<32xi32>
              scf.reduce
            } {acc.par_dims = #acc<par_dims[thread_x]>}
            scf.reduce
          } {acc.par_dims = #acc<par_dims[sequential]>}
          scf.reduce
        } {acc.par_dims = #acc<par_dims[block_x]>}
        scf.reduce
      } {acc.par_dims = #acc<par_dims[sequential]>,
         acc.gpu_block_redundant = #acc.gpu_block_redundant}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  return
}

gpu.module @cuda_device_mod {
  func.func private @use(memref<f64>)
  func.func private @use2(memref<25xf64>, memref<13xf64>)

  gpu.func @vector_slotless() attributes {acc.specialized_routine =
      #acc.specialized_routine<@acc_routine_vector_slotless, <vector>, "vector_slotless">} {
    %c32 = arith.constant 32 : index
    %tx = acc.par_width %c32 par_dim(#acc.par_dim<thread_x>)
    acc.compute_region launch(%arg0 = %tx) {
      acc.yield
    } <{origin = "acc.routine"}>
    gpu.return
  }

  gpu.func @vector_f64() attributes {acc.specialized_routine =
      #acc.specialized_routine<@acc_routine_vector_f64, <vector>, "vector_f64">} {
    %c32 = arith.constant 32 : index
    %tx = acc.par_width %c32 par_dim(#acc.par_dim<thread_x>)
    %priv = acc.privatize {acc.active_par_dims = #acc<active_par_dims[]>}
        : () -> !acc.private_type<memref<f64>>
    acc.compute_region launch(%arg0 = %tx) ins(%arg1 = %priv)
        : (!acc.private_type<memref<f64>>) {
      %local = acc.private_local %arg1 {acc.active_par_dims = #acc<active_par_dims[]>}
          : (!acc.private_type<memref<f64>>) -> memref<f64>
      acc.predicate_region {
        func.call @use(%local) : (memref<f64>) -> ()
      }
      acc.yield
    } <{origin = "acc.routine"}>
    gpu.return
  }

  gpu.func @vector_dev() attributes {acc.specialized_routine =
      #acc.specialized_routine<@acc_routine_vector_dev, <vector>, "vector_dev">} {
    %c32 = arith.constant 32 : index
    %tx = acc.par_width %c32 par_dim(#acc.par_dim<thread_x>)
    %priv = acc.privatize {acc.active_par_dims = #acc<active_par_dims[]>}
        : () -> !acc.private_type<memref<f64>>
    acc.compute_region launch(%arg0 = %tx) ins(%arg1 = %priv)
        : (!acc.private_type<memref<f64>>) {
      %local = acc.private_local %arg1 {acc.active_par_dims = #acc<active_par_dims[]>}
          : (!acc.private_type<memref<f64>>) -> memref<f64>
      acc.predicate_region {
        func.call @use(%local) : (memref<f64>) -> ()
      }
      acc.yield
    } <{origin = "acc.routine"}>
    gpu.return
  }

  gpu.func @vector_via() attributes {acc.specialized_routine =
      #acc.specialized_routine<@acc_routine_vector_via, <vector>, "vector_via">} {
    %c32 = arith.constant 32 : index
    %tx = acc.par_width %c32 par_dim(#acc.par_dim<thread_x>)
    acc.compute_region launch(%arg0 = %tx) {
      "test.conversion_call_op"() {callee = @vector_dev} : () -> ()
      acc.yield
    } <{origin = "acc.routine"}>
    gpu.return
  }

  gpu.func @gang_two() attributes {acc.specialized_routine =
      #acc.specialized_routine<@acc_routine_gang_two, <gang_dim1>, "gang_two">} {
    %c1 = arith.constant 1 : index
    %bx = acc.par_width %c1 par_dim(#acc.par_dim<block_x>)
    %tx = acc.par_width %c1 par_dim(#acc.par_dim<thread_x>)
    %priv0 = acc.privatize {acc.active_par_dims = #acc<active_par_dims[block_x]>}
        : () -> !acc.private_type<memref<25xf64>>
    %priv1 = acc.privatize {acc.active_par_dims = #acc<active_par_dims[block_x]>}
        : () -> !acc.private_type<memref<13xf64>>
    acc.compute_region launch(%arg0 = %bx, %arg1 = %tx) ins(%arg2 = %priv0, %arg3 = %priv1)
        : (!acc.private_type<memref<25xf64>>, !acc.private_type<memref<13xf64>>) {
      %local0 = acc.private_local %arg2
          {acc.active_par_dims = #acc<active_par_dims[block_x]>}
          : (!acc.private_type<memref<25xf64>>) -> memref<25xf64>
      %local1 = acc.private_local %arg3
          {acc.active_par_dims = #acc<active_par_dims[block_x]>}
          : (!acc.private_type<memref<13xf64>>) -> memref<13xf64>
      acc.predicate_region {
        func.call @use2(%local0, %local1) : (memref<25xf64>, memref<13xf64>) -> ()
      }
      acc.yield
    } <{origin = "acc.routine"}>
    gpu.return
  }
}
