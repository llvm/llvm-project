// RUN: mlir-translate -mlir-to-llvmir -split-input-file %s | FileCheck %s

// A worksharing loop combined with its parallel region (`parallel do`) does not
// need its own end-of-loop barrier on the host: the end of the parallel region
// synchronizes the team.

llvm.func @combined(%n : i32) {
  %c1 = llvm.mlir.constant(1 : i32) : i32
  omp.parallel {
    omp.wsloop {
      omp.loop_nest (%iv) : i32 = (%c1) to (%n) step (%c1) {
        omp.yield
      }
    }
    omp.terminator
  } {omp.combined}
  llvm.return
}

// CHECK-LABEL: define internal void @combined..omp_par
// CHECK:         call void @__kmpc_for_static_fini
// CHECK-NOT:     call void @__kmpc_barrier
// CHECK:         ret void

// -----

// The loop barrier must be kept if anything follows the loop in the region.

llvm.func @combined_trailing_op(%n : i32, %p : !llvm.ptr) {
  %c1 = llvm.mlir.constant(1 : i32) : i32
  omp.parallel {
    omp.wsloop {
      omp.loop_nest (%iv) : i32 = (%c1) to (%n) step (%c1) {
        omp.yield
      }
    }
    llvm.store %c1, %p : i32, !llvm.ptr
    omp.terminator
  } {omp.combined}
  llvm.return
}

// CHECK-LABEL: define internal void @combined_trailing_op..omp_par
// CHECK:         call void @__kmpc_for_static_fini
// CHECK:         call void @__kmpc_barrier
// CHECK:         store i32 1
// CHECK:         ret void

// -----

// Without the combined marker the loop barrier must be kept.

llvm.func @not_combined(%n : i32) {
  %c1 = llvm.mlir.constant(1 : i32) : i32
  omp.parallel {
    omp.wsloop {
      omp.loop_nest (%iv) : i32 = (%c1) to (%n) step (%c1) {
        omp.yield
      }
    }
    omp.terminator
  }
  llvm.return
}

// CHECK-LABEL: define internal void @not_combined..omp_par
// CHECK:         call void @__kmpc_for_static_fini
// CHECK:         call void @__kmpc_barrier
// CHECK:         ret void

// -----

omp.declare_reduction @add_f32 : f32 init {
^bb0(%arg0: f32):
  %0 = llvm.mlir.constant(0.0 : f32) : f32
  omp.yield(%0 : f32)
} combiner {
^bb0(%arg0: f32, %arg1: f32):
  %0 = llvm.fadd %arg0, %arg1 : f32
  omp.yield(%0 : f32)
}

// A reduction on a loop that ends a combined parallel needs neither a barrier
// before the combine nor one after it.

llvm.func @combined_reduction(%sum : !llvm.ptr, %n : i32) {
  %c1 = llvm.mlir.constant(1 : i32) : i32
  omp.parallel {
    omp.wsloop reduction(@add_f32 %sum -> %private : !llvm.ptr) {
      omp.loop_nest (%iv) : i32 = (%c1) to (%n) step (%c1) {
        omp.yield
      }
    }
    omp.terminator
  } {omp.combined}
  llvm.return
}

// CHECK-LABEL: define internal void @combined_reduction..omp_par
// CHECK-NOT:     @__kmpc_barrier
// CHECK:         call i32 @__kmpc_reduce_nowait(
// CHECK-NOT:     @__kmpc_barrier
// CHECK:         ret void

// -----

omp.declare_reduction @add_f32 : f32 init {
^bb0(%arg0: f32):
  %0 = llvm.mlir.constant(0.0 : f32) : f32
  omp.yield(%0 : f32)
} combiner {
^bb0(%arg0: f32, %arg1: f32):
  %0 = llvm.fadd %arg0, %arg1 : f32
  omp.yield(%0 : f32)
}

// Without the combined marker the blocking reduction and its barrier are kept.

llvm.func @not_combined_reduction(%sum : !llvm.ptr, %n : i32) {
  %c1 = llvm.mlir.constant(1 : i32) : i32
  omp.parallel {
    omp.wsloop reduction(@add_f32 %sum -> %private : !llvm.ptr) {
      omp.loop_nest (%iv) : i32 = (%c1) to (%n) step (%c1) {
        omp.yield
      }
    }
    omp.terminator
  }
  llvm.return
}

// CHECK-LABEL: define internal void @not_combined_reduction..omp_par
// CHECK:         call void @__kmpc_for_static_fini
// CHECK:         call void @__kmpc_barrier
// CHECK:         call i32 @__kmpc_reduce(
// CHECK:         call void @__kmpc_end_reduce(
// CHECK:         call void @__kmpc_barrier
// CHECK:         ret void

// -----

// The device lowering keeps the loop barrier even for a combined parallel.

module attributes {omp.is_target_device = true} {
  llvm.func @device_combined(%n : i32) attributes {omp.declare_target = #omp.declaretarget<device_type = any, capture_clause = to>} {
    %c1 = llvm.mlir.constant(1 : i32) : i32
    omp.parallel {
      omp.wsloop {
        omp.loop_nest (%iv) : i32 = (%c1) to (%n) step (%c1) {
          omp.yield
        }
      }
      omp.terminator
    } {omp.combined}
    llvm.return
  }
}

// CHECK-LABEL: define internal void @device_combined..omp_par.1(
// CHECK:         call void @__kmpc_for_static_loop_4u(
// CHECK:         call void @__kmpc_barrier(
// CHECK:         ret void
