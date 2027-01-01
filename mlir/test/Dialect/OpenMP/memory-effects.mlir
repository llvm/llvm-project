// RUN: mlir-opt %s --test-side-effects --verify-diagnostics

// Check the trait on omp.masked itself, independently of its body.
func.func @masked_recursive_memory_effects() {
  // expected-remark@+1 {{recursive memory effects}}
  omp.masked {
    omp.terminator
  }
  return
}

// Check the trait on omp.master itself, independently of its body.
func.func @master_recursive_memory_effects() {
  // expected-remark@+1 {{recursive memory effects}}
  omp.master {
    omp.terminator
  }
  return
}

func.func @sections_effects() {
  // An implicit barrier reads and writes unspecified memory.
  // expected-remark@below {{recursive memory effects}}
  // expected-remark@+2 {{found an instance of 'read' on resource '<Default>'}}
  // expected-remark@+1 {{found an instance of 'write' on resource '<Default>'}}
  omp.sections {
    omp.terminator
  }
  return
}

func.func @sections_nowait_effects() {
  // Nowait removes the implicit barrier effects.
  // expected-remark@below {{recursive memory effects}}
  // expected-remark@+1 {{operation has no memory effects}}
  omp.sections nowait {
    omp.terminator
  }
  return
}

omp.private {type = firstprivate} @private_i32 : memref<i32> copy {
^bb0(%original: memref<i32>, %private: memref<i32>):
  // expected-remark@+1 {{found an instance of 'read' on op operand 0, on resource '<Default>'}}
  %v = memref.load %original[] : memref<i32>
  // expected-remark@+1 {{found an instance of 'write' on op operand 1, on resource '<Default>'}}
  memref.store %v, %private[] : memref<i32>
  omp.yield(%private : memref<i32>)
}
omp.private {type = private} @private_ptr : !llvm.ptr

func.func @sections_bounded_private_effects(%x: memref<i32>, %y: !llvm.ptr) {
  // expected-remark@below {{recursive memory effects}}
  // expected-remark@below {{found an instance of 'read' on op operand 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'allocate' on block argument 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on block argument 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'free' on block argument 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'read' on op operand 1, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'allocate' on block argument 1, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on block argument 1, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'free' on block argument 1, on resource '<Default>'}}
  omp.sections nowait private(@private_i32 %x -> %px,
      @private_ptr %y -> %py : memref<i32>, !llvm.ptr) {
    omp.terminator
  } <{private_assume_bounded_recipe_effects}>
  return
}

func.func @sections_unbounded_private_effects(%x: memref<i32>) {
  // Without the flag, all private recipe effects are arbitrary.
  // expected-remark@below {{recursive memory effects}}
  // expected-remark@below {{found an instance of 'read' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'allocate' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'free' on resource '<Default>'}}
  omp.sections nowait private(@private_i32 %x -> %px : memref<i32>) {
    omp.terminator
  }
  return
}

omp.declare_reduction @add_f32 : f32
init {
^bb0(%unused: f32):
  // expected-remark@+1 {{operation has no memory effects}}
  %zero = arith.constant 0.0 : f32
  omp.yield(%zero : f32)
}
combiner {
^bb0(%lhs: f32, %rhs: f32):
  // expected-remark@+1 {{operation has no memory effects}}
  %sum = arith.addf %lhs, %rhs : f32
  omp.yield(%sum : f32)
}

func.func @sections_bounded_reduction_effects(%x: memref<f32>) {
  // expected-remark@below {{recursive memory effects}}
  // expected-remark@below {{found an instance of 'allocate' on block argument 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'free' on block argument 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'read' on block argument 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on block argument 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'read' on op operand 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on op operand 0, on resource '<Default>'}}
  omp.sections nowait reduction(@add_f32 %x -> %private_x : memref<f32>) {
    omp.terminator
  } <{reduction_assume_bounded_recipe_effects}>
  return
}

func.func @sections_unbounded_reduction_effects(%x: memref<f32>) {
  // Without the flag, even a pure recipe is modeled with arbitrary effects.
  // expected-remark@below {{recursive memory effects}}
  // expected-remark@below {{found an instance of 'read' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'allocate' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'free' on resource '<Default>'}}
  omp.sections nowait reduction(@add_f32 %x -> %p : memref<f32>) {
    omp.terminator
  }
  return
}

func.func @sections_bounded_private_unbounded_reduction(%x: memref<i32>, %y: memref<f32>) {
  // A bounded private clause does not constrain an unbounded reduction clause.
  // expected-remark@below {{recursive memory effects}}
  // expected-remark@below {{found an instance of 'read' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'allocate' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'free' on resource '<Default>'}}
  omp.sections nowait private(@private_i32 %x -> %px : memref<i32>)
      reduction(@add_f32 %y -> %py : memref<f32>) {
    omp.terminator
  } <{private_assume_bounded_recipe_effects}>
  return
}

func.func @sections_unbounded_private_bounded_reduction(%x: memref<i32>, %y: memref<f32>) {
  // A bounded reduction clause does not constrain an unbounded private clause.
  // expected-remark@below {{recursive memory effects}}
  // expected-remark@below {{found an instance of 'read' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'allocate' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'free' on resource '<Default>'}}
  omp.sections nowait private(@private_i32 %x -> %px : memref<i32>)
      reduction(@add_f32 %y -> %py : memref<f32>) {
    omp.terminator
  } <{reduction_assume_bounded_recipe_effects}>
  return
}

func.func @sections_bounded_private_bounded_reduction(%x: memref<i32>, %y: memref<f32>) {
  // The private and reduction clauses make independent assumptions.
  // expected-remark@below {{recursive memory effects}}
  // expected-remark@below {{found an instance of 'read' on op operand 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'allocate' on block argument 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on block argument 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'free' on block argument 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'read' on op operand 1, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on op operand 1, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'allocate' on block argument 1, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'free' on block argument 1, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'read' on block argument 1, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on block argument 1, on resource '<Default>'}}
  omp.sections nowait private(@private_i32 %x -> %px : memref<i32>)
      reduction(@add_f32 %y -> %py : memref<f32>) {
    omp.terminator
  } <{private_assume_bounded_recipe_effects, reduction_assume_bounded_recipe_effects}>
  return
}

func.func @parallel_effects() {
  // Check the parallel operation independently of its body and recipes.
  // expected-remark@below {{recursive memory effects}}
  // expected-remark@below {{operation has no memory effects}}
  omp.parallel {
    omp.terminator
  }
  return
}

func.func @parallel_bounded_private_unbounded_reduction(%x: memref<i32>, %y: memref<f32>) {
  // A bounded private clause does not constrain an unbounded reduction clause.
  // expected-remark@below {{recursive memory effects}}
  // expected-remark@below {{found an instance of 'read' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'allocate' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'free' on resource '<Default>'}}
  omp.parallel private(@private_i32 %x -> %px : memref<i32>)
      reduction(@add_f32 %y -> %py : memref<f32>) {
    omp.terminator
  } <{private_assume_bounded_recipe_effects}>
  return
}

func.func @parallel_unbounded_private_bounded_reduction(%x: memref<i32>, %y: memref<f32>) {
  // A bounded reduction clause does not constrain an unbounded private clause.
  // expected-remark@below {{recursive memory effects}}
  // expected-remark@below {{found an instance of 'read' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'allocate' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'free' on resource '<Default>'}}
  omp.parallel private(@private_i32 %x -> %px : memref<i32>)
      reduction(@add_f32 %y -> %py : memref<f32>) {
    omp.terminator
  } <{reduction_assume_bounded_recipe_effects}>
  return
}

func.func @parallel_bounded_private_bounded_reduction(%x: memref<i32>, %y: memref<f32>) {
  // The private and reduction clauses make independent assumptions.
  // expected-remark@below {{recursive memory effects}}
  // expected-remark@below {{found an instance of 'read' on op operand 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'allocate' on block argument 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on block argument 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'free' on block argument 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'read' on op operand 1, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on op operand 1, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'allocate' on block argument 1, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'free' on block argument 1, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'read' on block argument 1, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on block argument 1, on resource '<Default>'}}
  omp.parallel private(@private_i32 %x -> %px : memref<i32>)
      reduction(@add_f32 %y -> %py : memref<f32>) {
    omp.terminator
  } <{private_assume_bounded_recipe_effects, reduction_assume_bounded_recipe_effects}>
  return
}

func.func private @copy_i32(memref<i32>, memref<i32>)
func.func private @copy_ptr(!llvm.ptr, !llvm.ptr)

func.func @single_unbounded_copyprivate_effects(%x: memref<i32>) {
  // An unannotated copy function may access arbitrary memory, allocate or free.
  // expected-remark@below {{recursive memory effects}}
  // expected-remark@below @times(2) {{found an instance of 'read' on resource '<Default>'}}
  // expected-remark@below @times(2) {{found an instance of 'write' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'allocate' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'free' on resource '<Default>'}}
  omp.single copyprivate(%x -> @copy_i32 : memref<i32>) {
    omp.terminator
  }
  return
}

func.func @single_bounded_copyprivate_effects(%x: memref<i32>, %y: !llvm.ptr) {
  // expected-remark@below {{recursive memory effects}}
  // expected-remark@below {{found an instance of 'read' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'read' on op operand 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on op operand 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'read' on op operand 1, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on op operand 1, on resource '<Default>'}}
  omp.single copyprivate(%x -> @copy_i32 : memref<i32>, %y -> @copy_ptr : !llvm.ptr) {
    omp.terminator
  } <{copyprivate_assume_bounded_recipe_effects}>
  return
}

func.func @single_bounded_private_unbounded_copyprivate(%x: memref<i32>, %y: memref<i32>) {
  // A bounded private clause does not constrain the copy function.
  // expected-remark@below {{recursive memory effects}}
  // expected-remark@below @times(2) {{found an instance of 'read' on resource '<Default>'}}
  // expected-remark@below @times(2) {{found an instance of 'write' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'allocate' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'free' on resource '<Default>'}}
  omp.single copyprivate(%x -> @copy_i32 : memref<i32>)
      private(@private_i32 %y -> %py : memref<i32>) {
    omp.terminator
  } <{private_assume_bounded_recipe_effects}>
  return
}

func.func @single_unbounded_private_bounded_copyprivate(%x: memref<i32>, %y: memref<i32>) {
  // A bounded copy function does not constrain the private recipe.
  // expected-remark@below {{recursive memory effects}}
  // expected-remark@below @times(2) {{found an instance of 'read' on resource '<Default>'}}
  // expected-remark@below @times(2) {{found an instance of 'write' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'allocate' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'free' on resource '<Default>'}}
  omp.single copyprivate(%x -> @copy_i32 : memref<i32>)
      private(@private_i32 %y -> %py : memref<i32>) {
    omp.terminator
  } <{copyprivate_assume_bounded_recipe_effects}>
  return
}

func.func @single_bounded_private_bounded_copyprivate(%x: memref<i32>, %y: memref<i32>) {
  // expected-remark@below {{recursive memory effects}}
  // expected-remark@below {{found an instance of 'read' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'read' on op operand 1, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'allocate' on block argument 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on block argument 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'free' on block argument 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'read' on op operand 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on op operand 0, on resource '<Default>'}}
  omp.single copyprivate(%x -> @copy_i32 : memref<i32>)
      private(@private_i32 %y -> %py : memref<i32>) {
    omp.terminator
  } <{copyprivate_assume_bounded_recipe_effects, private_assume_bounded_recipe_effects}>
  return
}

func.func @single_empty_copyprivate_effects() {
  // expected-remark@below {{recursive memory effects}}
  // expected-remark@below {{operation has no memory effects}}
  omp.single nowait {
    omp.terminator
  } <{copyprivate_assume_bounded_recipe_effects}>
  return
}

func.func @taskgroup_plain() {
  // Without a reduction, only the task scheduling point has effects.
  // expected-remark@below {{recursive memory effects}}
  // expected-remark@below {{found an instance of 'read' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on resource '<Default>'}}
  omp.taskgroup {
    omp.terminator
  }
  return
}

// CHECK-LABEL: func.func @taskgroup_bounded_reduction(
// CHECK: omp.taskgroup task_reduction(
// CHECK: } <task_reduction_assume_bounded_recipe_effects>
func.func @taskgroup_bounded_reduction(%x: memref<f32>, %y: !llvm.ptr) {
  // The scheduling point still reads and writes unspecified memory. Bounded
  // recipes additionally affect each original variable and private accumulator.
  // expected-remark@below {{recursive memory effects}}
  // expected-remark@below {{found an instance of 'read' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'allocate' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'free' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'read' on op operand 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on op operand 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'read' on block argument 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on block argument 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'read' on op operand 1, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on op operand 1, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'read' on block argument 1, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on block argument 1, on resource '<Default>'}}
  omp.taskgroup task_reduction(
      @add_f32 %x -> %private_x,
      byref @add_f32 %y -> %private_y : memref<f32>, !llvm.ptr) {
    omp.terminator
  } <{task_reduction_assume_bounded_recipe_effects}>
  return
}

func.func @taskgroup_unbounded_reduction(%x: memref<f32>) {
  // Without a reduced recipe effects attribute, assume arbitrary effects.
  // expected-remark@below {{recursive memory effects}}
  // expected-remark@below @times(2) {{found an instance of 'read' on resource '<Default>'}}
  // expected-remark@below @times(2) {{found an instance of 'write' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'allocate' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'free' on resource '<Default>'}}
  omp.taskgroup task_reduction(
      @add_f32 %x -> %private_x : memref<f32>) {
    omp.terminator
  }
  return
}

func.func @taskwait_plain() {
  // expected-remark@+2 {{found an instance of 'read' on resource '<Default>'}}
  // expected-remark@+1 {{found an instance of 'write' on resource '<Default>'}}
  omp.taskwait
  return
}

func.func @taskwait_nowait_depend(%x: memref<i32>) {
  // expected-remark@+2 {{found an instance of 'read' on resource '<Default>'}}
  // expected-remark@+1 {{found an instance of 'write' on resource '<Default>'}}
  omp.taskwait depend(taskdependout -> %x : memref<i32>) nowait
  return
}

func.func @taskwait_depend_iterated(%ptr : !omp.iterated<!llvm.ptr>) {
  // expected-remark@+2 {{found an instance of 'read' on resource '<Default>'}}
  // expected-remark@+1 {{found an instance of 'write' on resource '<Default>'}}
  omp.taskwait depend(taskdependout -> %ptr : !omp.iterated<!llvm.ptr>) nowait
  return
}

func.func @task_effects() {
  // A task scheduling point reads and writes unspecified memory.
  // expected-remark@below {{recursive memory effects}}
  // expected-remark@below {{found an instance of 'read' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on resource '<Default>'}}
  omp.task {
    omp.terminator
  }
  return
}

func.func @task_in_reduction(%x: memref<f32>) {
  // Both the scheduling point and the unbounded recipe read and write memory.
  // expected-remark@below {{recursive memory effects}}
  // expected-remark@below @times(2) {{found an instance of 'read' on resource '<Default>'}}
  // expected-remark@below @times(2) {{found an instance of 'write' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'allocate' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'free' on resource '<Default>'}}
  omp.task in_reduction(@add_f32 %x -> %private_x : memref<f32>) {
    omp.terminator
  }
  return
}

func.func @task_private(%x: memref<i32>) {
  // Both the scheduling point and the unbounded recipe read and write memory.
  // expected-remark@below {{recursive memory effects}}
  // expected-remark@below @times(2) {{found an instance of 'read' on resource '<Default>'}}
  // expected-remark@below @times(2) {{found an instance of 'write' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'allocate' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'free' on resource '<Default>'}}
  omp.task private(@private_i32 %x -> %private_x : memref<i32>) {
    omp.terminator
  }
  return
}

func.func @task_bounded_private_effects(%x: memref<i32>) {
  // expected-remark@below {{recursive memory effects}}
  // expected-remark@below {{found an instance of 'read' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'read' on op operand 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'allocate' on block argument 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on block argument 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'free' on block argument 0, on resource '<Default>'}}
  omp.task private(@private_i32 %x -> %private_x : memref<i32>) {
    omp.terminator
  } <{private_assume_bounded_recipe_effects}>
  return
}

func.func @task_bounded_in_reduction_effects(%x: memref<f32>) {
  // In-reduction accumulators may reuse storage, so allocation and free effects
  // are not tied to the block argument.
  // expected-remark@below {{recursive memory effects}}
  // expected-remark@below {{found an instance of 'read' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'read' on op operand 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on op operand 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'allocate' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'free' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'read' on block argument 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on block argument 0, on resource '<Default>'}}
  omp.task in_reduction(@add_f32 %x -> %private_x : memref<f32>) {
    omp.terminator
  } <{in_reduction_assume_bounded_recipe_effects}>
  return
}

func.func @task_bounded_in_reduction_bounded_private_effects(%x: memref<f32>, %y: memref<i32>) {
  // expected-remark@below {{recursive memory effects}}
  // expected-remark@below {{found an instance of 'read' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'read' on op operand 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on op operand 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'allocate' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'free' on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'read' on block argument 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on block argument 0, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'read' on op operand 1, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'write' on block argument 1, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'allocate' on block argument 1, on resource '<Default>'}}
  // expected-remark@below {{found an instance of 'free' on block argument 1, on resource '<Default>'}}
  omp.task in_reduction(@add_f32 %x -> %private_x : memref<f32>)
      private(@private_i32 %y -> %private_y : memref<i32>) {
    omp.terminator
  } <{in_reduction_assume_bounded_recipe_effects, private_assume_bounded_recipe_effects}>
  return
}

func.func @threadprivate_effects(%sym_addr: memref<i32>) {
  // expected-remark@+3 {{found an instance of 'read' on op operand 0, on resource '<Default>'}}
  // expected-remark@+2 {{found an instance of 'write' on op result 0, on resource '<Default>'}}
  // expected-remark@+1 {{found an instance of 'allocate' on resource '<Default>'}}
  %tls_addr = omp.threadprivate %sym_addr
      : memref<i32> -> memref<i32>
  return
}
