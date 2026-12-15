// RUN: mlir-translate -mlir-to-llvmir -split-input-file -verify-diagnostics %s

// -----

llvm.func @target_enter_data_iterated_depend(%x: !llvm.ptr) {
  %one = llvm.mlir.constant(1 : i64) : i64
  %it = omp.iterator(%i: i64) = (%one to %one step %one) {
    omp.yield(%x : !llvm.ptr)
  } -> !omp.iterated<!llvm.ptr>
  // expected-error@+2 {{Unhandled clause depend in omp.target_enter_data}}
  // expected-error@+1 {{LLVM Translation failed}}
  omp.target_enter_data depend(taskdependin -> %it : !omp.iterated<!llvm.ptr>) {
    omp.terminator
  }
  llvm.return
}

// -----

llvm.func @target_exit_data_iterated_depend(%x: !llvm.ptr) {
  %one = llvm.mlir.constant(1 : i64) : i64
  %it = omp.iterator(%i: i64) = (%one to %one step %one) {
    omp.yield(%x : !llvm.ptr)
  } -> !omp.iterated<!llvm.ptr>
  // expected-error@+2 {{Unhandled clause depend in omp.target_exit_data}}
  // expected-error@+1 {{LLVM Translation failed}}
  omp.target_exit_data depend(taskdependin -> %it : !omp.iterated<!llvm.ptr>) {
    omp.terminator
  }
  llvm.return
}

// -----

llvm.func @target_update_iterated_depend(%x: !llvm.ptr) {
  %one = llvm.mlir.constant(1 : i64) : i64
  %it = omp.iterator(%i: i64) = (%one to %one step %one) {
    omp.yield(%x : !llvm.ptr)
  } -> !omp.iterated<!llvm.ptr>
  // expected-error@+2 {{Unhandled clause depend in omp.target_update}}
  // expected-error@+1 {{LLVM Translation failed}}
  omp.target_update depend(taskdependin -> %it : !omp.iterated<!llvm.ptr>) {
    omp.terminator
  }
  llvm.return
}

// -----


llvm.func @atomic_hint(%v : !llvm.ptr, %x : !llvm.ptr, %expr : i32) {
  // expected-warning@below {{hint clause discarded}}
  omp.atomic.capture hint(uncontended) {
    omp.atomic.read %x = %v : !llvm.ptr, !llvm.ptr, i32
    omp.atomic.write %v = %expr : !llvm.ptr, i32
  }

  // expected-warning@below {{hint clause discarded}}
  omp.atomic.read %x = %v hint(contended) : !llvm.ptr, !llvm.ptr, i32

  // expected-warning@below {{hint clause discarded}}
  omp.atomic.write %v = %expr hint(nonspeculative) : !llvm.ptr, i32

  // expected-warning@below {{hint clause discarded}}
  omp.atomic.update hint(speculative) %x : !llvm.ptr {
  ^bb0(%arg0: i32):
    %result = llvm.add %arg0, %expr : i32
    omp.yield(%result : i32)
  }

  llvm.return
}

// -----

llvm.func @distribute_allocate(%lb : i32, %ub : i32, %step : i32, %x : !llvm.ptr) {
  // expected-error@below {{not yet implemented: Unhandled clause allocate in omp.distribute operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.distribute}}
  omp.distribute allocate(%x : !llvm.ptr -> %x : !llvm.ptr) {
    omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
      omp.yield
    }
  }
  llvm.return
}

// -----

llvm.func @distribute_order(%lb : i32, %ub : i32, %step : i32) {
  // expected-error@below {{not yet implemented: Unhandled clause order in omp.distribute operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.distribute}}
  omp.distribute order(concurrent) {
    omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
      omp.yield
    }
  }
  llvm.return
}

// -----

omp.private {type = private} @parallel_bad_allocator_private : i32

llvm.func @parallel_bad_allocator(%allocator : f32, %x : !llvm.ptr) {
  // expected-error@below {{OpenMP allocator operand must have integer or pointer type}}
  // expected-error@below {{LLVM Translation failed for operation: omp.parallel}}
  omp.parallel allocate(%allocator : f32 -> %x : !llvm.ptr) allocate_private_indices([0])
      private(@parallel_bad_allocator_private %x -> %private : !llvm.ptr) {
    omp.terminator
  }
  llvm.return
}

// -----

llvm.func @sections_allocate(%x : !llvm.ptr) {
  // expected-error@below {{not yet implemented: Unhandled clause allocate in omp.sections operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.sections}}
  omp.sections allocate(%x : !llvm.ptr -> %x : !llvm.ptr) {
    omp.terminator
  }
  llvm.return
}

// -----

omp.private {type = private} @x.privatizer : i32 init {
^bb0(%mold: !llvm.ptr, %private: !llvm.ptr):
  %c0 = llvm.mlir.constant(0 : i32) : i32
  llvm.store %c0, %private : i32, !llvm.ptr
  omp.yield(%private: !llvm.ptr)
}
llvm.func @sections_private(%x : !llvm.ptr) {
  // expected-error@below {{not yet implemented: Unhandled clause privatization in omp.sections operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.sections}}
  omp.sections private(@x.privatizer %x -> %arg0 : !llvm.ptr) {
    omp.terminator
  }
  llvm.return
}


// -----

omp.declare_reduction @add_f32 : f32
init {
^bb0(%arg: f32):
  %0 = llvm.mlir.constant(0.0 : f32) : f32
  omp.yield (%0 : f32)
}
combiner {
^bb1(%arg0: f32, %arg1: f32):
  %1 = llvm.fadd %arg0, %arg1 : f32
  omp.yield (%1 : f32)
}
atomic {
^bb2(%arg2: !llvm.ptr, %arg3: !llvm.ptr):
  %2 = llvm.load %arg3 : !llvm.ptr -> f32
  llvm.atomicrmw fadd %arg2, %2 monotonic : !llvm.ptr, f32
  omp.yield
}
llvm.func @simd_reduction(%lb : i32, %ub : i32, %step : i32, %x : !llvm.ptr) {
  // expected-error@below {{not yet implemented: Unhandled clause reduction with modifier in omp.simd operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.simd}}
  omp.simd reduction(inscan @add_f32 %x -> %prv : !llvm.ptr) {
    omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
      omp.scan inclusive(%prv : !llvm.ptr)
      omp.yield
    }
  }
  llvm.return
}

// -----

omp.declare_reduction @add_f32 : f32
init {
^bb0(%arg: f32):
  %0 = llvm.mlir.constant(0.0 : f32) : f32
  omp.yield (%0 : f32)
}
combiner {
^bb1(%arg0: f32, %arg1: f32):
  %1 = llvm.fadd %arg0, %arg1 : f32
  omp.yield (%1 : f32)
}
atomic {
^bb2(%arg2: !llvm.ptr, %arg3: !llvm.ptr):
  %2 = llvm.load %arg3 : !llvm.ptr -> f32
  llvm.atomicrmw fadd %arg2, %2 monotonic : !llvm.ptr, f32
  omp.yield
}
llvm.func @parallel_task_reduction_modifier_byref(%x : !llvm.ptr) {
  // expected-error@below {{not yet implemented: Unhandled clause task reduction modifier with by-ref reduction in omp.parallel operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.parallel}}
  omp.parallel reduction(task byref @add_f32 %x -> %prv : !llvm.ptr) {
    omp.terminator
  }
  llvm.return
}

// -----

omp.declare_reduction @add_f32 : f32
init {
^bb0(%arg: f32):
  %0 = llvm.mlir.constant(0.0 : f32) : f32
  omp.yield (%0 : f32)
}
combiner {
^bb1(%arg0: f32, %arg1: f32):
  %1 = llvm.fadd %arg0, %arg1 : f32
  omp.yield (%1 : f32)
}
atomic {
^bb2(%arg2: !llvm.ptr, %arg3: !llvm.ptr):
  %2 = llvm.load %arg3 : !llvm.ptr -> f32
  llvm.atomicrmw fadd %arg2, %2 monotonic : !llvm.ptr, f32
  omp.yield
}
llvm.func @scan_reduction(%lb : i32, %ub : i32, %step : i32, %x : !llvm.ptr) {
  // expected-error@below {{LLVM Translation failed for operation: omp.parallel}}
  omp.parallel {
    // expected-error@below {{LLVM Translation failed for operation: omp.wsloop}}
    omp.wsloop reduction(inscan @add_f32 %x -> %prv : !llvm.ptr) {
      // expected-error@below {{LLVM Translation failed for operation: omp.loop_nest}}
      omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
        // expected-error@below {{not yet implemented: Unhandled clause exclusive in omp.scan operation}}
        // expected-error@below {{LLVM Translation failed for operation: omp.scan}}
        omp.scan exclusive(%prv : !llvm.ptr)
        omp.yield
      }
    }
    omp.terminator
  }
  llvm.return
}

// -----

omp.declare_reduction @add_f32 : f32
init {
^bb0(%arg: f32):
  %0 = llvm.mlir.constant(0.0 : f32) : f32
  omp.yield (%0 : f32)
}
combiner {
^bb1(%arg0: f32, %arg1: f32):
  %1 = llvm.fadd %arg0, %arg1 : f32
  omp.yield (%1 : f32)
}
atomic {
^bb2(%arg2: !llvm.ptr, %arg3: !llvm.ptr):
  %2 = llvm.load %arg3 : !llvm.ptr -> f32
  llvm.atomicrmw fadd %arg2, %2 monotonic : !llvm.ptr, f32
  omp.yield
}
llvm.func @scan_reduction_byref(%lb : i32, %ub : i32, %step : i32, %x : !llvm.ptr) {
  // expected-error@below {{LLVM Translation failed for operation: omp.parallel}}
  omp.parallel {
    // expected-error@below {{not yet implemented: Unhandled clause inscan reduction modifier with by-ref reduction in omp.wsloop operation}}
    // expected-error@below {{LLVM Translation failed for operation: omp.wsloop}}
    omp.wsloop reduction(inscan byref @add_f32 %x -> %prv : !llvm.ptr) {
      omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
        omp.scan inclusive(%prv : !llvm.ptr)
        omp.yield
      }
    }
    omp.terminator
  }
  llvm.return
}

// -----

omp.declare_reduction @add_f32 : f32
init {
^bb0(%arg: f32):
  %0 = llvm.mlir.constant(0.0 : f32) : f32
  omp.yield (%0 : f32)
}
combiner {
^bb1(%arg0: f32, %arg1: f32):
  %1 = llvm.fadd %arg0, %arg1 : f32
  omp.yield (%1 : f32)
}
atomic {
^bb2(%arg2: !llvm.ptr, %arg3: !llvm.ptr):
  %2 = llvm.load %arg3 : !llvm.ptr -> f32
  llvm.atomicrmw fadd %arg2, %2 monotonic : !llvm.ptr, f32
  omp.yield
}
llvm.func @scan_reduction_orphaned(%lb : i32, %ub : i32, %step : i32, %x : !llvm.ptr) {
  // expected-error@below {{not yet implemented: Unhandled clause inscan reduction on an orphaned worksharing loop (no enclosing parallel region) in omp.wsloop operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.wsloop}}
  omp.wsloop reduction(inscan @add_f32 %x -> %prv : !llvm.ptr) {
    omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
      omp.scan inclusive(%prv : !llvm.ptr)
      omp.yield
    }
  }
  llvm.return
}

// -----

omp.declare_reduction @add_f32 : f32
init {
^bb0(%arg: f32):
  %0 = llvm.mlir.constant(0.0 : f32) : f32
  omp.yield (%0 : f32)
}
combiner {
^bb1(%arg0: f32, %arg1: f32):
  %1 = llvm.fadd %arg0, %arg1 : f32
  omp.yield (%1 : f32)
}
atomic {
^bb2(%arg2: !llvm.ptr, %arg3: !llvm.ptr):
  %2 = llvm.load %arg3 : !llvm.ptr -> f32
  llvm.atomicrmw fadd %arg2, %2 monotonic : !llvm.ptr, f32
  omp.yield
}
llvm.func @scan_reduction_multidim(%lb : i32, %ub : i32, %step : i32, %x : !llvm.ptr) {
  // expected-error@below {{LLVM Translation failed for operation: omp.parallel}}
  omp.parallel {
    // expected-error@below {{not yet implemented: Unhandled clause inscan reduction on a collapsed (multi-dimensional) loop nest in omp.wsloop operation}}
    // expected-error@below {{LLVM Translation failed for operation: omp.wsloop}}
    omp.wsloop reduction(inscan @add_f32 %x -> %prv : !llvm.ptr) {
      omp.loop_nest (%iv, %iv2) : i32 = (%lb, %lb) to (%ub, %ub) step (%step, %step) collapse(2) {
        omp.scan inclusive(%prv : !llvm.ptr)
        omp.yield
      }
    }
    omp.terminator
  }
  llvm.return
}

// -----

omp.declare_reduction @add_f32 : f32
init {
^bb0(%arg: f32):
  %0 = llvm.mlir.constant(0.0 : f32) : f32
  omp.yield (%0 : f32)
}
combiner {
^bb1(%arg0: f32, %arg1: f32):
  %1 = llvm.fadd %arg0, %arg1 : f32
  omp.yield (%1 : f32)
}
llvm.func @scan_reduction_tiled(%lb : i32, %ub : i32, %step : i32, %x : !llvm.ptr, %y : !llvm.ptr) {
  // expected-error@below {{LLVM Translation failed for operation: omp.parallel}}
  omp.parallel {
    // expected-error@below {{not yet implemented: Unhandled clause inscan reduction on a tiled loop nest in omp.wsloop operation}}
    // expected-error@below {{LLVM Translation failed for operation: omp.wsloop}}
    omp.wsloop reduction(inscan @add_f32 %x -> %px, inscan @add_f32 %y -> %py : !llvm.ptr, !llvm.ptr) {
      omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) tiles(4) {
        omp.scan inclusive(%px, %py : !llvm.ptr, !llvm.ptr)
        omp.yield
      }
    }
    omp.terminator
  }
  llvm.return
}

// -----

omp.declare_reduction @add_f32 : f32
init {
^bb0(%arg: f32):
  %0 = llvm.mlir.constant(0.0 : f32) : f32
  omp.yield (%0 : f32)
}
combiner {
^bb1(%arg0: f32, %arg1: f32):
  %1 = llvm.fadd %arg0, %arg1 : f32
  omp.yield (%1 : f32)
}
atomic {
^bb2(%arg2: !llvm.ptr, %arg3: !llvm.ptr):
  %2 = llvm.load %arg3 : !llvm.ptr -> f32
  llvm.atomicrmw fadd %arg2, %2 monotonic : !llvm.ptr, f32
  omp.yield
}
omp.private {type = linear} @lin.i32 : i32
llvm.func @scan_reduction_linear(%lb : i32, %ub : i32, %step : i32, %x : !llvm.ptr, %lin : !llvm.ptr) {
  // expected-error@below {{LLVM Translation failed for operation: omp.parallel}}
  omp.parallel {
    // expected-error@below {{not yet implemented: Unhandled clause inscan reduction with linear clause in omp.wsloop operation}}
    // expected-error@below {{LLVM Translation failed for operation: omp.wsloop}}
    omp.wsloop linear(@lin.i32 %lin -> %larg : !llvm.ptr = %step : i32) linear_var_types([i32]) reduction(inscan @add_f32 %x -> %prv : !llvm.ptr) {
      omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
        omp.scan inclusive(%prv : !llvm.ptr)
        omp.yield
      }
    }
    omp.terminator
  }
  llvm.return
}

// -----

omp.declare_reduction @add_i32 : i32 init {
^bb0(%arg0: i32):
  %0 = llvm.mlir.constant(0 : i32) : i32
  omp.yield(%0 : i32)
} combiner {
^bb0(%arg0: i32, %arg1: i32):
  %0 = llvm.add %arg0, %arg1 : i32
  omp.yield(%0 : i32)
}
llvm.func @scan_reduction_side_effect_cross_use(%lb : i32, %ub : i32, %step : i32, %a : !llvm.ptr, %b : !llvm.ptr, %x : !llvm.ptr) {
  // expected-error@below {{LLVM Translation failed for operation: omp.parallel}}
  omp.parallel {
    // expected-error@below {{LLVM Translation failed for operation: omp.wsloop}}
    omp.wsloop reduction(inscan @add_i32 %x -> %prv : !llvm.ptr) {
      // expected-error@below {{LLVM Translation failed for operation: omp.loop_nest}}
      omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
        %e = llvm.load %a : !llvm.ptr -> i32
        %v = llvm.load %prv : !llvm.ptr -> i32
        %s = llvm.add %v, %e : i32
        llvm.store %s, %prv : i32, !llvm.ptr
        // expected-error@below {{not yet implemented: non-recomputable value defined before omp.scan and used after it}}
        // expected-error@below {{LLVM Translation failed for operation: omp.scan}}
        omp.scan inclusive(%prv : !llvm.ptr)
        llvm.store %e, %b : i32, !llvm.ptr
        omp.yield
      }
    }
    omp.terminator
  }
  llvm.return
}

// -----

llvm.func @single_allocate(%x : !llvm.ptr) {
  // expected-error@below {{not yet implemented: Unhandled clause allocate in omp.single operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.single}}
  omp.single allocate(%x : !llvm.ptr -> %x : !llvm.ptr) {
    omp.terminator
  }
  llvm.return
}

// -----

omp.private {type = private} @x.privatizer : i32 init {
^bb0(%mold: !llvm.ptr, %private: !llvm.ptr):
  %c0 = llvm.mlir.constant(0 : i32) : i32
  llvm.store %c0, %private : i32, !llvm.ptr
  omp.yield(%private: !llvm.ptr)
}
llvm.func @single_private(%x : !llvm.ptr) {
  // expected-error@below {{not yet implemented: Unhandled clause privatization in omp.single operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.single}}
  omp.single private(@x.privatizer %x -> %arg0 : !llvm.ptr) {
    omp.terminator
  }
  llvm.return
}

// -----

llvm.func @target_allocate(%x : !llvm.ptr) {
  // expected-error@below {{not yet implemented: Unhandled clause allocate in omp.target operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.target}}
  omp.target kernel_type(generic) allocate(%x : !llvm.ptr -> %x : !llvm.ptr) {
    omp.terminator
  }
  llvm.return
}

// -----

omp.declare_reduction @add_f32 : f32
init {
^bb0(%arg: f32):
  %0 = llvm.mlir.constant(0.0 : f32) : f32
  omp.yield (%0 : f32)
}
combiner {
^bb1(%arg0: f32, %arg1: f32):
  %1 = llvm.fadd %arg0, %arg1 : f32
  omp.yield (%1 : f32)
}
atomic {
^bb2(%arg2: !llvm.ptr, %arg3: !llvm.ptr):
  %2 = llvm.load %arg3 : !llvm.ptr -> f32
  llvm.atomicrmw fadd %arg2, %2 monotonic : !llvm.ptr, f32
  omp.yield
}
llvm.func @target_in_reduction_byref(%x : !llvm.ptr) {
  %m = omp.map.info var_ptr(%x : !llvm.ptr, f32) map_clauses(tofrom) capture(ByRef) -> !llvm.ptr
  // expected-error@below {{not yet implemented: Unhandled clause in_reduction with byref modifier in omp.target operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.target}}
  omp.target kernel_type(generic) in_reduction(byref @add_f32 %x : !llvm.ptr) map_entries(%m -> %arg : !llvm.ptr) {
    omp.terminator
  }
  llvm.return
}

// -----

omp.declare_reduction @add_cleanup_f32 : f32
init {
^bb0(%arg: f32):
  %0 = llvm.mlir.constant(0.0 : f32) : f32
  omp.yield (%0 : f32)
}
combiner {
^bb1(%arg0: f32, %arg1: f32):
  %1 = llvm.fadd %arg0, %arg1 : f32
  omp.yield (%1 : f32)
}
cleanup {
^bb2(%arg2: f32):
  omp.yield
}
llvm.func @target_in_reduction_cleanup(%x : !llvm.ptr) {
  %m = omp.map.info var_ptr(%x : !llvm.ptr, f32) map_clauses(tofrom) capture(ByRef) -> !llvm.ptr
  // expected-error@below {{not yet implemented: Unhandled clause in_reduction with cleanup region in omp.target operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.target}}
  omp.target kernel_type(generic) in_reduction(@add_cleanup_f32 %x : !llvm.ptr) map_entries(%m -> %arg : !llvm.ptr) {
    omp.terminator
  }
  llvm.return
}

// -----

omp.declare_reduction @add_two_arg_init_i32 : !llvm.ptr alloc {
^bb0(%arg: !llvm.ptr):
  %0 = llvm.mlir.constant(1 : i64) : i64
  %1 = llvm.alloca %0 x i32 : (i64) -> !llvm.ptr
  omp.yield(%1 : !llvm.ptr)
} init {
^bb0(%arg0: !llvm.ptr, %arg1: !llvm.ptr):
  %0 = llvm.mlir.constant(0 : i32) : i32
  llvm.store %0, %arg1 : i32, !llvm.ptr
  omp.yield(%arg1 : !llvm.ptr)
} combiner {
^bb1(%arg0: !llvm.ptr, %arg1: !llvm.ptr):
  %0 = llvm.load %arg0 : !llvm.ptr -> i32
  %1 = llvm.load %arg1 : !llvm.ptr -> i32
  %2 = llvm.add %0, %1 : i32
  llvm.store %2, %arg0 : i32, !llvm.ptr
  omp.yield(%arg0 : !llvm.ptr)
}
llvm.func @target_in_reduction_two_arg_init(%x : !llvm.ptr) {
  %m = omp.map.info var_ptr(%x : !llvm.ptr, i32) map_clauses(tofrom) capture(ByRef) -> !llvm.ptr
  // expected-error@below {{not yet implemented: Unhandled clause in_reduction with two-argument initializer in omp.target operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.target}}
  omp.target kernel_type(generic) in_reduction(@add_two_arg_init_i32 %x : !llvm.ptr) map_entries(%m -> %arg : !llvm.ptr) {
    omp.terminator
  }
  llvm.return
}

// -----

omp.declare_reduction @add_dup_map_f32 : f32
init {
^bb0(%arg: f32):
  %0 = llvm.mlir.constant(0.0 : f32) : f32
  omp.yield (%0 : f32)
}
combiner {
^bb0(%arg0: f32, %arg1: f32):
  %1 = llvm.fadd %arg0, %arg1 : f32
  omp.yield (%1 : f32)
}
llvm.func @target_in_reduction_duplicate_map(%x : !llvm.ptr) {
  // The in_reduction variable %x has two matching map_entries entries for the
  // same var_ptr. The translation cannot disambiguate which map block argument
  // to redirect, so it must reject this as ambiguous.
  %m1 = omp.map.info var_ptr(%x : !llvm.ptr, f32) map_clauses(tofrom) capture(ByRef) -> !llvm.ptr
  %m2 = omp.map.info var_ptr(%x : !llvm.ptr, f32) map_clauses(tofrom) capture(ByRef) -> !llvm.ptr
  // expected-error@below {{in_reduction variable on omp.target has multiple matching map_entries entries; the redirect target is ambiguous}}
  // expected-error@below {{LLVM Translation failed for operation: omp.target}}
  omp.target kernel_type(generic) in_reduction(@add_dup_map_f32 %x : !llvm.ptr) map_entries(%m1 -> %arg1, %m2 -> %arg2 : !llvm.ptr, !llvm.ptr) {
    omp.terminator
  }
  llvm.return
}

// -----

llvm.func @target_enter_data_depend(%x: !llvm.ptr) {
  // expected-error@below {{not yet implemented: Unhandled clause depend in omp.target_enter_data operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.target_enter_data}}
  omp.target_enter_data depend(taskdependin -> %x : !llvm.ptr) {
    omp.terminator
  }
  llvm.return
}

// -----

llvm.func @target_exit_data_depend(%x: !llvm.ptr) {
  // expected-error@below {{not yet implemented: Unhandled clause depend in omp.target_exit_data operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.target_exit_data}}
  omp.target_exit_data depend(taskdependin -> %x : !llvm.ptr) {
    omp.terminator
  }
  llvm.return
}

// -----

llvm.func @target_update_depend(%x: !llvm.ptr) {
  // expected-error@below {{not yet implemented: Unhandled clause depend in omp.target_update operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.target_update}}
  omp.target_update depend(taskdependin -> %x : !llvm.ptr) {
    omp.terminator
  }
  llvm.return
}

// -----

llvm.func @task_allocate(%x : !llvm.ptr) {
  // expected-error@below {{not yet implemented: Unhandled clause allocate in omp.task operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.task}}
  omp.task allocate(%x : !llvm.ptr -> %x : !llvm.ptr) {
    omp.terminator
  }
  llvm.return
}

// -----

omp.declare_reduction @add_f32 : f32
init {
^bb0(%arg: f32):
  %0 = llvm.mlir.constant(0.0 : f32) : f32
  omp.yield (%0 : f32)
}
combiner {
^bb1(%arg0: f32, %arg1: f32):
  %1 = llvm.fadd %arg0, %arg1 : f32
  omp.yield (%1 : f32)
}
atomic {
^bb2(%arg2: !llvm.ptr, %arg3: !llvm.ptr):
  %2 = llvm.load %arg3 : !llvm.ptr -> f32
  llvm.atomicrmw fadd %arg2, %2 monotonic : !llvm.ptr, f32
  omp.yield
}
llvm.func @task_in_reduction_byref(%x : !llvm.ptr) {
  // expected-error@below {{not yet implemented: Unhandled clause in_reduction with byref modifier in omp.task operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.task}}
  omp.task in_reduction(byref @add_f32 %x -> %prv : !llvm.ptr) {
    omp.terminator
  }
  llvm.return
}

// -----

llvm.func @taskgroup_allocate(%x : !llvm.ptr) {
  // expected-error@below {{not yet implemented: Unhandled clause allocate in omp.taskgroup operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.taskgroup}}
  omp.taskgroup allocate(%x : !llvm.ptr -> %x : !llvm.ptr) {
    omp.terminator
  }
  llvm.return
}

// -----

omp.declare_reduction @add_f32 : f32
init {
^bb0(%arg: f32):
  %0 = llvm.mlir.constant(0.0 : f32) : f32
  omp.yield (%0 : f32)
}
combiner {
^bb1(%arg0: f32, %arg1: f32):
  %1 = llvm.fadd %arg0, %arg1 : f32
  omp.yield (%1 : f32)
}
atomic {
^bb2(%arg2: !llvm.ptr, %arg3: !llvm.ptr):
  %2 = llvm.load %arg3 : !llvm.ptr -> f32
  llvm.atomicrmw fadd %arg2, %2 monotonic : !llvm.ptr, f32
  omp.yield
}
llvm.func @taskgroup_task_reduction_byref(%x : !llvm.ptr) {
  // expected-error@below {{not yet implemented: Unhandled clause task_reduction with byref modifier in omp.taskgroup operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.taskgroup}}
  omp.taskgroup task_reduction(byref @add_f32 %x -> %prv : !llvm.ptr) {
    omp.terminator
  }
  llvm.return
}
// -----

omp.declare_reduction @add_i32_cleanup : i32
init {
^bb0(%arg: i32):
  %c0 = llvm.mlir.constant(0 : i32) : i32
  omp.yield(%c0 : i32)
}
combiner {
^bb0(%a: i32, %b: i32):
  %s = llvm.add %a, %b : i32
  omp.yield(%s : i32)
}
cleanup {
^bb0(%a: i32):
  omp.yield
}
llvm.func @taskgroup_task_reduction_cleanup(%x : !llvm.ptr) {
  // expected-error@below {{not yet implemented: task_reduction with cleanup region in omp.taskgroup}}
  // expected-error@below {{LLVM Translation failed for operation: omp.taskgroup}}
  omp.taskgroup task_reduction(@add_i32_cleanup %x -> %prv : !llvm.ptr) {
    omp.terminator
  }
  llvm.return
}
// -----

omp.declare_reduction @add_i32_2arg_init : !llvm.ptr
alloc {
^bb0(%mold: !llvm.ptr):
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %0 = llvm.alloca %c1 x i32 : (i32) -> !llvm.ptr
  omp.yield(%0 : !llvm.ptr)
}
init {
^bb0(%mold: !llvm.ptr, %alloc: !llvm.ptr):
  %c0 = llvm.mlir.constant(0 : i32) : i32
  llvm.store %c0, %alloc : i32, !llvm.ptr
  omp.yield(%alloc : !llvm.ptr)
}
combiner {
^bb0(%a: !llvm.ptr, %b: !llvm.ptr):
  omp.yield(%a : !llvm.ptr)
}
llvm.func @taskgroup_task_reduction_two_arg_init(%x : !llvm.ptr) {
  // expected-error@below {{not yet implemented: task_reduction with two-argument initializer in omp.taskgroup}}
  // expected-error@below {{LLVM Translation failed for operation: omp.taskgroup}}
  omp.taskgroup task_reduction(@add_i32_2arg_init %x -> %prv : !llvm.ptr) {
    omp.terminator
  }
  llvm.return
}
// -----

llvm.func @taskloop_allocate(%lb : i32, %ub : i32, %step : i32, %x : !llvm.ptr) {
  // expected-error@below {{LLVM Translation failed for operation: omp.taskloop.context}}
  // expected-error@below {{not yet implemented: Unhandled clause allocate in omp.taskloop.context operation}}
  omp.taskloop.context allocate(%x : !llvm.ptr -> %x : !llvm.ptr) {
    omp.taskloop.wrapper {
      omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
        omp.yield
      }
    }
    omp.terminator
  } {omp.combined}
  llvm.return
}

// -----
omp.declare_reduction @add_reduction_i32 : i32 init {
  ^bb0(%arg0: i32):
    %0 = llvm.mlir.constant(0 : i32) : i32
    omp.yield(%0 : i32)
  } combiner {
  ^bb0(%arg0: i32, %arg1: i32):
    %0 = llvm.add %arg0, %arg1 : i32
    omp.yield(%0 : i32)
  }

llvm.func @taskloop_inreduction_byref(%lb : i32, %ub : i32, %step : i32, %x : !llvm.ptr) {
  // expected-error@below {{not yet implemented: Unhandled clause in_reduction with byref modifier in omp.taskloop.context operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.taskloop.context}}
  omp.taskloop.context in_reduction(byref @add_reduction_i32 %x -> %arg0 : !llvm.ptr) {
    omp.taskloop.wrapper {
      omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
        omp.yield
      }
    }
    omp.terminator
  } {omp.combined}
  llvm.return
}

// -----
omp.declare_reduction @add_reduction_i32 : i32 init {
  ^bb0(%arg0: i32):
    %0 = llvm.mlir.constant(0 : i32) : i32
    omp.yield(%0 : i32)
  } combiner {
  ^bb0(%arg0: i32, %arg1: i32):
    %0 = llvm.add %arg0, %arg1 : i32
    omp.yield(%0 : i32)
  }

llvm.func @taskloop_reduction_byref(%lb : i32, %ub : i32, %step : i32, %x : !llvm.ptr) {
  // expected-error@below {{not yet implemented: Unhandled clause reduction with byref modifier in omp.taskloop.context operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.taskloop.context}}
  omp.taskloop.context reduction(byref @add_reduction_i32 %x -> %arg0 : !llvm.ptr) {
    omp.taskloop.wrapper {
      omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
        omp.yield
      }
    }
    omp.terminator
  } {omp.combined}
  llvm.return
}

// -----
omp.declare_reduction @add_reduction_cleanup_i32 : i32 init {
  ^bb0(%arg0: i32):
    %0 = llvm.mlir.constant(0 : i32) : i32
    omp.yield(%0 : i32)
  } combiner {
  ^bb0(%arg0: i32, %arg1: i32):
    %0 = llvm.add %arg0, %arg1 : i32
    omp.yield(%0 : i32)
  } cleanup {
  ^bb0(%arg0: i32):
    omp.yield
  }

llvm.func @taskloop_reduction_cleanup(%lb : i32, %ub : i32, %step : i32, %x : !llvm.ptr) {
  // expected-error@below {{not yet implemented: reduction with cleanup region in omp.taskloop.context}}
  // expected-error@below {{LLVM Translation failed for operation: omp.taskloop.context}}
  omp.taskloop.context reduction(@add_reduction_cleanup_i32 %x -> %arg0 : !llvm.ptr) {
    omp.taskloop.wrapper {
      omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
        omp.yield
      }
    }
    omp.terminator
  } {omp.combined}
  llvm.return
}

// -----

omp.declare_reduction @add_reduction_modifier_i32 : i32 init {
  ^bb0(%arg0: i32):
    %0 = llvm.mlir.constant(0 : i32) : i32
    omp.yield(%0 : i32)
  } combiner {
  ^bb0(%arg0: i32, %arg1: i32):
    %0 = llvm.add %arg0, %arg1 : i32
    omp.yield(%0 : i32)
  }

llvm.func @taskloop_reduction_modifier(%lb : i32, %ub : i32, %step : i32, %x : !llvm.ptr) {
  // expected-error@below {{not yet implemented: Unhandled clause reduction with modifier in omp.taskloop.context operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.taskloop.context}}
  omp.taskloop.context reduction(inscan @add_reduction_modifier_i32 %x -> %arg0 : !llvm.ptr) {
    omp.taskloop.wrapper {
      omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
        omp.yield
      }
    }
    omp.terminator
  } {omp.combined}
  llvm.return
}

// -----

omp.declare_reduction @add_reduction_two_arg_init_i32 : !llvm.ptr alloc {
  %0 = llvm.mlir.constant(1 : i64) : i64
  %1 = llvm.alloca %0 x i32 : (i64) -> !llvm.ptr
  omp.yield(%1 : !llvm.ptr)
} init {
  ^bb0(%arg0: !llvm.ptr, %arg1: !llvm.ptr):
    omp.yield(%arg1 : !llvm.ptr)
} combiner {
  ^bb0(%arg0: !llvm.ptr, %arg1: !llvm.ptr):
    omp.yield(%arg0 : !llvm.ptr)
}

llvm.func @taskloop_reduction_two_arg_init(%lb : i32, %ub : i32, %step : i32, %x : !llvm.ptr) {
  // expected-error@below {{not yet implemented: reduction with two-argument initializer in omp.taskloop.context}}
  // expected-error@below {{LLVM Translation failed for operation: omp.taskloop.context}}
  omp.taskloop.context reduction(@add_reduction_two_arg_init_i32 %x -> %arg0 : !llvm.ptr) {
    omp.taskloop.wrapper {
      omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
        omp.yield
      }
    }
    omp.terminator
  } {omp.combined}
  llvm.return
}

// -----

// `nowait` on dispatch is unimplemented for OpenMP <= 5.1; from 5.2 it has no
// effect and is accepted (see openmp-dispatch.mlir).
module attributes {omp.version = #omp.version<version = 51>} {
  llvm.func @dispatch_nowait() {
    // expected-error@below {{not yet implemented: Unhandled clause nowait in omp.dispatch operation}}
    // expected-error@below {{LLVM Translation failed for operation: omp.dispatch}}
    omp.dispatch nowait {
      omp.terminator
    }
    llvm.return
  }
}

// -----

llvm.func @teams_allocate(%x : !llvm.ptr) {
  // expected-error@below {{not yet implemented: Unhandled clause allocate in omp.teams operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.teams}}
  omp.teams allocate(%x : !llvm.ptr -> %x : !llvm.ptr) {
    omp.terminator
  }
  llvm.return
}

// -----

omp.private {type = private} @x.privatizer : i32 init {
^bb0(%mold: !llvm.ptr, %private: !llvm.ptr):
  %c0 = llvm.mlir.constant(0 : i32) : i32
  llvm.store %c0, %private : i32, !llvm.ptr
  omp.yield(%private: !llvm.ptr)
}
llvm.func @teams_private(%x : !llvm.ptr) {
  // expected-error@below {{not yet implemented: Unhandled clause privatization in omp.teams operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.teams}}
  omp.teams private(@x.privatizer %x -> %arg0 : !llvm.ptr) {
    omp.terminator
  }
  llvm.return
}

// -----

llvm.func @teams_num_teams_multi_dim(%lb : i32, %ub : i32) {
  // expected-error@below {{not yet implemented: Unhandled clause num_teams with multi-dimensional values in omp.teams operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.teams}}
  omp.teams num_teams(to %ub, %ub, %ub : i32, i32, i32) {
    omp.terminator
  }
  llvm.return
}

// -----

llvm.func @parallel_num_threads_multi_dim(%lb : i32, %ub : i32) {
  // expected-error@below {{not yet implemented: Unhandled clause num_threads with multi-dimensional values in omp.parallel operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.parallel}}
  omp.parallel num_threads(%lb, %ub : i32, i32) {
    omp.terminator
  }
  llvm.return
}

// -----

llvm.func @teams_thread_limit_multi_dim(%lb : i32, %ub : i32) {
  // expected-error@below {{not yet implemented: Unhandled clause thread_limit with multi-dimensional values in omp.teams operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.teams}}
  omp.teams thread_limit(%lb, %ub : i32, i32) {
    omp.terminator
  }
  llvm.return
}

// -----

llvm.func @teams_dyn_groupprivate(%dyn_size : i32) {
  // expected-error@below {{not yet implemented: Unhandled clause dyn_groupprivate in omp.teams operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.teams}}
  omp.teams dyn_groupprivate(%dyn_size : i32) {
    omp.terminator
  }
  llvm.return
}

// -----

llvm.func @wsloop_allocate(%lb : i32, %ub : i32, %step : i32, %x : !llvm.ptr) {
  // expected-error@below {{not yet implemented: Unhandled clause allocate in omp.wsloop operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.wsloop}}
  omp.wsloop allocate(%x : !llvm.ptr -> %x : !llvm.ptr) {
    omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
      omp.yield
    }
  }
  llvm.return
}

// -----
llvm.func @wsloop_order(%lb : i32, %ub : i32, %step : i32) {
  // expected-error@below {{not yet implemented: Unhandled clause order in omp.wsloop operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.wsloop}}
  omp.wsloop order(concurrent) {
    omp.loop_nest (%iv) : i32 = (%lb) to (%ub) step (%step) {
      omp.yield
    }
  }
  llvm.return
}

// -----

llvm.func @target_enter_data_map_iterator(%addr : !llvm.ptr) {
  %c0 = llvm.mlir.constant(0 : i64) : i64
  %c10 = llvm.mlir.constant(10 : i64) : i64
  %c1 = llvm.mlir.constant(1 : i64) : i64
  %it = omp.iterator(%iv: i64) = (%c0 to %c10 step %c1) {
    %m = omp.map.info var_ptr(%addr : !llvm.ptr, i32) map_clauses(to) capture(ByRef) name("") -> !llvm.ptr
    omp.yield(%m : !llvm.ptr)
  } -> !omp.iterated<!llvm.ptr>
  // expected-error@below {{not yet implemented: Unhandled clause map/motion clause with iterator modifier in omp.target_enter_data operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.target_enter_data}}
  omp.target_enter_data map_iterated(%it : !omp.iterated<!llvm.ptr>) {}
  llvm.return
}

// -----

llvm.func @target_exit_data_map_iterator(%addr : !llvm.ptr) {
  %c0 = llvm.mlir.constant(0 : i64) : i64
  %c10 = llvm.mlir.constant(10 : i64) : i64
  %c1 = llvm.mlir.constant(1 : i64) : i64
  %it = omp.iterator(%iv: i64) = (%c0 to %c10 step %c1) {
    %m = omp.map.info var_ptr(%addr : !llvm.ptr, i32) map_clauses(from) capture(ByRef) name("") -> !llvm.ptr
    omp.yield(%m : !llvm.ptr)
  } -> !omp.iterated<!llvm.ptr>
  // expected-error@below {{not yet implemented: Unhandled clause map/motion clause with iterator modifier in omp.target_exit_data operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.target_exit_data}}
  omp.target_exit_data map_iterated(%it : !omp.iterated<!llvm.ptr>) {}
  llvm.return
}

// -----

llvm.func @target_update_map_iterator(%addr : !llvm.ptr) {
  %c0 = llvm.mlir.constant(0 : i64) : i64
  %c10 = llvm.mlir.constant(10 : i64) : i64
  %c1 = llvm.mlir.constant(1 : i64) : i64
  %it = omp.iterator(%iv: i64) = (%c0 to %c10 step %c1) {
    %m = omp.map.info var_ptr(%addr : !llvm.ptr, i32) map_clauses(to) capture(ByRef) name("") -> !llvm.ptr
    omp.yield(%m : !llvm.ptr)
  } -> !omp.iterated<!llvm.ptr>
  // expected-error@below {{not yet implemented: Unhandled clause map/motion clause with iterator modifier in omp.target_update operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.target_update}}
  omp.target_update map_iterated(%it : !omp.iterated<!llvm.ptr>)
  llvm.return
}

// -----

llvm.func @target_map_iterated_unsupported(%addr : !llvm.ptr) {
  %c0 = llvm.mlir.constant(0 : i64) : i64
  %c10 = llvm.mlir.constant(10 : i64) : i64
  %c1 = llvm.mlir.constant(1 : i64) : i64
  %map = omp.map.info var_ptr(%addr : !llvm.ptr, i32) map_clauses(tofrom) capture(ByRef) name("") -> !llvm.ptr
  %it = omp.iterator(%iv: i64) = (%c0 to %c10 step %c1) {
    %m = omp.map.info var_ptr(%addr : !llvm.ptr, i32) map_clauses(tofrom) capture(ByRef) name("") -> !llvm.ptr
    omp.yield(%m : !llvm.ptr)
  } -> !omp.iterated<!llvm.ptr>
  // expected-error@below {{not yet implemented: Unhandled clause map/motion clause with iterator modifier in omp.target operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.target}}
  omp.target kernel_type(generic) map_iterated(%it : !omp.iterated<!llvm.ptr>) map_entries(%map -> %arg0 : !llvm.ptr) {
    omp.terminator
  }
  llvm.return
}

// -----

llvm.func @target_data_map_iterator(%addr : !llvm.ptr) {
  %c0 = llvm.mlir.constant(0 : i64) : i64
  %c10 = llvm.mlir.constant(10 : i64) : i64
  %c1 = llvm.mlir.constant(1 : i64) : i64
  %it = omp.iterator(%iv: i64) = (%c0 to %c10 step %c1) {
    %m = omp.map.info var_ptr(%addr : !llvm.ptr, i32) map_clauses(tofrom) capture(ByRef) name("") -> !llvm.ptr
    omp.yield(%m : !llvm.ptr)
  } -> !omp.iterated<!llvm.ptr>
  // expected-error@below {{not yet implemented: Unhandled clause map/motion clause with iterator modifier in omp.target_data operation}}
  // expected-error@below {{LLVM Translation failed for operation: omp.target_data}}
  omp.target_data map_iterated(%it : !omp.iterated<!llvm.ptr>) {}
  llvm.return
}

// -----

module attributes {omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  // Translation does not support mappers with multi-dimensional iterators.
  omp.declare_mapper @mapper_with_iterator : !llvm.struct<"mapper_type", (i32)> {
  ^bb0(%arg: !llvm.ptr):
    %c0 = llvm.mlir.constant(0 : i64) : i64
    %c10 = llvm.mlir.constant(10 : i64) : i64
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %it = omp.iterator(%iv: i64, %jv: i64) = (%c0 to %c10 step %c1, %c0 to %c10 step %c1) {
      %m = omp.map.info var_ptr(%arg : !llvm.ptr, !llvm.struct<"mapper_type", (i32)>) map_clauses(tofrom) capture(ByRef) name("") -> !llvm.ptr
      omp.yield(%m : !llvm.ptr)
    } -> !omp.iterated<!llvm.ptr>
    // expected-error@below {{not yet implemented: Unhandled clause map/motion clause with iterator modifier in omp.declare_mapper.info operation}}
    omp.declare_mapper.info map_iterated(%it : !omp.iterated<!llvm.ptr>)
  }

  llvm.func @target_mapper_iterator(%addr : !llvm.ptr) {
    %map = omp.map.info var_ptr(%addr : !llvm.ptr, !llvm.struct<"mapper_type", (i32)>) map_clauses(tofrom) capture(ByRef) mapper(@mapper_with_iterator) name("") -> !llvm.ptr
    // expected-error@below {{LLVM Translation failed for operation: omp.target}}
    omp.target kernel_type(generic) map_entries(%map -> %arg0 : !llvm.ptr) {
      omp.terminator
    }
    llvm.return
  }
}

// -----

module attributes {omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  omp.declare_mapper @mapper_with_iterator : !llvm.struct<"mapper_type", (i32)> {
  ^bb0(%arg: !llvm.ptr):
    %c0 = llvm.mlir.constant(0 : i64) : i64
    %c10 = llvm.mlir.constant(10 : i64) : i64
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %it = omp.iterator(%iv: i64, %jv: i64) = (%c0 to %c10 step %c1, %c0 to %c10 step %c1) {
      %m = omp.map.info var_ptr(%arg : !llvm.ptr, !llvm.struct<"mapper_type", (i32)>) map_clauses(tofrom) capture(ByRef) name("") -> !llvm.ptr
      omp.yield(%m : !llvm.ptr)
    } -> !omp.iterated<!llvm.ptr>
    // expected-error@below {{not yet implemented: Unhandled clause map/motion clause with iterator modifier in omp.declare_mapper.info operation}}
    omp.declare_mapper.info map_iterated(%it : !omp.iterated<!llvm.ptr>)
  }

  llvm.func @target_if_mapper_iterator(%addr : !llvm.ptr, %cond : i1) {
    %map = omp.map.info var_ptr(%addr : !llvm.ptr, !llvm.struct<"mapper_type", (i32)>) map_clauses(tofrom) capture(ByRef) mapper(@mapper_with_iterator) name("") -> !llvm.ptr
    // expected-error@below {{LLVM Translation failed for operation: omp.target}}
    omp.target kernel_type(generic) if(%cond) map_entries(%map -> %arg0 : !llvm.ptr) {
      omp.terminator
    }
    llvm.return
  }
}

// -----

module attributes {omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  // Translation attaches a descriptor to the elements of one iterated entry
  // only, so two entries of the same descriptor are not supported.
  omp.declare_mapper @mapper_shared_descriptor : !llvm.struct<"s", (struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>)> {
  ^bb0(%arg: !llvm.ptr):
    %c0 = llvm.mlir.constant(0 : i64) : i64
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %c4 = llvm.mlir.constant(4 : i64) : i64
    %desc = llvm.getelementptr %arg[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"s", (struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>)>
    %it1 = omp.iterator(%iv: i64) = (%c0 to %c1 step %c1) {
      %baddr = llvm.getelementptr %desc[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>
      %bounds = omp.map.bounds lower_bound(%iv : i64) upper_bound(%iv : i64) extent(%c4 : i64) stride(%c4 : i64) start_idx(%c0 : i64) stride_in_bytes(true)
      %m = omp.map.info var_ptr(%desc : !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>) map_clauses(tofrom, ref_ptee) capture(ByRef) var_ptr_ptr(%baddr : !llvm.ptr, i32) bounds(%bounds) name("") -> !llvm.ptr
      omp.yield(%m : !llvm.ptr)
    } -> !omp.iterated<!llvm.ptr>
    %it2 = omp.iterator(%jv: i64) = (%c0 to %c1 step %c1) {
      %baddr = llvm.getelementptr %desc[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>
      %hi = llvm.add %jv, %c4 : i64
      %bounds = omp.map.bounds lower_bound(%hi : i64) upper_bound(%hi : i64) extent(%c4 : i64) stride(%c4 : i64) start_idx(%c0 : i64) stride_in_bytes(true)
      %m = omp.map.info var_ptr(%desc : !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>) map_clauses(tofrom, ref_ptee) capture(ByRef) var_ptr_ptr(%baddr : !llvm.ptr, i32) bounds(%bounds) name("") -> !llvm.ptr
      omp.yield(%m : !llvm.ptr)
    } -> !omp.iterated<!llvm.ptr>
    // expected-error@below {{not yet implemented: Unhandled clause map/motion clause with iterator modifier in omp.declare_mapper.info operation}}
    omp.declare_mapper.info map_iterated(%it1, %it2 : !omp.iterated<!llvm.ptr>, !omp.iterated<!llvm.ptr>)
  }

  llvm.func @target_data_shared_descriptor(%addr : !llvm.ptr) {
    %map = omp.map.info var_ptr(%addr : !llvm.ptr, !llvm.struct<"s", (struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>)>) map_clauses(tofrom) capture(ByRef) mapper(@mapper_shared_descriptor) name("") -> !llvm.ptr
    // expected-error@below {{LLVM Translation failed for operation: omp.target_data}}
    omp.target_data map_entries(%map : !llvm.ptr) {
      omp.terminator
    }
    llvm.return
  }
}

// -----

module attributes {omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  // An iterated entry with a descriptor in var_ptr and its base address in
  // var_ptr_ptr is only supported as a ref_ptee map of the pointee.
  omp.declare_mapper @mapper_pointee_without_ref_ptee : !llvm.struct<"s", (struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>)> {
  ^bb0(%arg: !llvm.ptr):
    %c0 = llvm.mlir.constant(0 : i64) : i64
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %c4 = llvm.mlir.constant(4 : i64) : i64
    %desc = llvm.getelementptr %arg[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"s", (struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>)>
    %it = omp.iterator(%iv: i64) = (%c0 to %c1 step %c1) {
      %baddr = llvm.getelementptr %desc[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>
      %bounds = omp.map.bounds lower_bound(%iv : i64) upper_bound(%iv : i64) extent(%c4 : i64) stride(%c4 : i64) start_idx(%c0 : i64) stride_in_bytes(true)
      %m = omp.map.info var_ptr(%desc : !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>) map_clauses(tofrom) capture(ByRef) var_ptr_ptr(%baddr : !llvm.ptr, i32) bounds(%bounds) name("") -> !llvm.ptr
      omp.yield(%m : !llvm.ptr)
    } -> !omp.iterated<!llvm.ptr>
    // expected-error@below {{not yet implemented: Unhandled clause map/motion clause with iterator modifier in omp.declare_mapper.info operation}}
    omp.declare_mapper.info map_iterated(%it : !omp.iterated<!llvm.ptr>)
  }

  llvm.func @target_data_pointee_without_ref_ptee(%addr : !llvm.ptr) {
    %map = omp.map.info var_ptr(%addr : !llvm.ptr, !llvm.struct<"s", (struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>)>) map_clauses(tofrom) capture(ByRef) mapper(@mapper_pointee_without_ref_ptee) name("") -> !llvm.ptr
    // expected-error@below {{LLVM Translation failed for operation: omp.target_data}}
    omp.target_data map_entries(%map : !llvm.ptr) {
      omp.terminator
    }
    llvm.return
  }
}

// -----

module attributes {omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  omp.declare_mapper @inner_child : !llvm.struct<"e", (i32, i32)> {
  ^bb0(%arg: !llvm.ptr):
    %x = llvm.getelementptr %arg[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"e", (i32, i32)>
    %mx = omp.map.info var_ptr(%x : !llvm.ptr, i32) map_clauses(tofrom) capture(ByRef) name("") -> !llvm.ptr
    omp.declare_mapper.info map_entries(%mx : !llvm.ptr)
  }

  // Elements of the variable with a mapper of their own are not supported
  // beside the elements of an ALLOCATABLE component.
  omp.declare_mapper @mapper_child_and_pointee : !llvm.struct<"s", (struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>, array<4 x struct<"e", (i32, i32)>>)> {
  ^bb0(%arg: !llvm.ptr):
    %c0 = llvm.mlir.constant(0 : i64) : i64
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %c3 = llvm.mlir.constant(3 : i64) : i64
    %c4 = llvm.mlir.constant(4 : i64) : i64
    %desc = llvm.getelementptr %arg[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"s", (struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>, array<4 x struct<"e", (i32, i32)>>)>
    %mdesc = omp.map.info var_ptr(%desc : !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>) map_clauses(always, to) capture(ByRef) name("") -> !llvm.ptr
    %parent = omp.map.info var_ptr(%arg : !llvm.ptr, !llvm.struct<"s", (struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>, array<4 x struct<"e", (i32, i32)>>)>) map_clauses(storage) capture(ByRef) members(%mdesc : [0] : !llvm.ptr) name("") partial_map(true) -> !llvm.ptr
    %ite = omp.iterator(%iv: i64) = (%c0 to %c3 step %c1) {
      %field = llvm.getelementptr %arg[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"s", (struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>, array<4 x struct<"e", (i32, i32)>>)>
      %bounds = omp.map.bounds lower_bound(%iv : i64) upper_bound(%iv : i64) extent(%c4 : i64) stride(%c1 : i64) start_idx(%c0 : i64)
      %m = omp.map.info var_ptr(%field : !llvm.ptr, !llvm.array<4 x struct<"e", (i32, i32)>>) map_clauses(tofrom) capture(ByRef) bounds(%bounds) mapper(@inner_child) name("") -> !llvm.ptr
      omp.yield(%m : !llvm.ptr)
    } -> !omp.iterated<!llvm.ptr>
    %ita = omp.iterator(%jv: i64) = (%c0 to %c3 step %c1) {
      %baddr = llvm.getelementptr %desc[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>
      %bounds = omp.map.bounds lower_bound(%jv : i64) upper_bound(%jv : i64) extent(%c4 : i64) stride(%c4 : i64) start_idx(%c0 : i64) stride_in_bytes(true)
      %m = omp.map.info var_ptr(%desc : !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>) map_clauses(tofrom, ref_ptee) capture(ByRef) var_ptr_ptr(%baddr : !llvm.ptr, i32) bounds(%bounds) name("") -> !llvm.ptr
      omp.yield(%m : !llvm.ptr)
    } -> !omp.iterated<!llvm.ptr>
    // expected-error@below {{not yet implemented: Unhandled clause map/motion clause with iterator modifier in omp.declare_mapper.info operation}}
    omp.declare_mapper.info map_entries(%parent, %mdesc : !llvm.ptr, !llvm.ptr) map_iterated(%ite, %ita : !omp.iterated<!llvm.ptr>, !omp.iterated<!llvm.ptr>)
  }

  llvm.func @target_data_child_and_pointee(%addr : !llvm.ptr) {
    %map = omp.map.info var_ptr(%addr : !llvm.ptr, !llvm.struct<"s", (struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>, array<4 x struct<"e", (i32, i32)>>)>) map_clauses(tofrom) capture(ByRef) mapper(@mapper_child_and_pointee) name("") -> !llvm.ptr
    // expected-error@below {{LLVM Translation failed for operation: omp.target_data}}
    omp.target_data map_entries(%map : !llvm.ptr) {
      omp.terminator
    }
    llvm.return
  }
}
