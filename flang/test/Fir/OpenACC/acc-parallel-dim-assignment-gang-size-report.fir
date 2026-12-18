// -debug-only=acc-launch-plan logs, for each grid dimension sized from a loop
// trip count, the kernel location and the sized grid width (constant, runtime,
// or unknown trip count).

// REQUIRES: asserts
// RUN: fir-opt --pass-pipeline="builtin.module(func.func(acc-parallel-dim-assignment{preferred-max-blocks-x=65535}))" -debug-only=acc-launch-plan %s --split-input-file -o /dev/null 2>&1 | FileCheck %s

// A constant trip count over the default vector width: 1280 / 128.
// CHECK: grid size (#acc.par_dim<block_x>) at loc("file.f90":10:{{[0-9]+}}): 10{{$}}
func.func @constant_tc() {
  acc.compute_region {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c1280 = arith.constant 1280 : index
    scf.parallel (%arg0) = (%c0) to (%c1280) step (%c1) {
      scf.reduce
    }
    acc.yield
  } <{origin = "acc.parallel"}> loc("file.f90":10:7)
  return
}

// -----

// A constant gang size above the grid limit is clamped to it.
// CHECK: grid size (#acc.par_dim<block_x>) at loc("file.f90":11:{{[0-9]+}}): 65535{{$}}
func.func @constant_tc_clamped() {
  acc.compute_region {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %big = arith.constant 100000000 : index
    scf.parallel (%arg0) = (%c0) to (%big) step (%c1) {
      scf.reduce
    }
    acc.yield
  } <{origin = "acc.parallel"}> loc("file.f90":11:7)
  return
}

// -----

// A given vector width: 1024 / 32.
// CHECK: grid size (#acc.par_dim<block_x>) at loc("file.f90":12:{{[0-9]+}}): 32{{$}}
func.func @constant_tc_given_vector() {
  %c32 = arith.constant 32 : index
  %thread_x = acc.par_width %c32 par_dim(#acc.par_dim<thread_x>)
  acc.kernel_environment {
    acc.compute_region launch(%arg1 = %thread_x) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c1024 = arith.constant 1024 : index
      scf.parallel (%i) = (%c0) to (%c1024) step (%c1) {
        scf.reduce
      } {acc.par_dims = #acc<par_dims[block_x, thread_x]>}
      acc.yield
    } <{origin = "acc.parallel"}> loc("file.f90":12:7)
  }
  return
}

// -----

// A chunk size divides the gang size further: 1024 / (32 * 4).
// CHECK: grid size (#acc.par_dim<block_x>) at loc("file.f90":13:{{[0-9]+}}): 8{{$}}
func.func @constant_tc_chunk() {
  %c32 = arith.constant 32 : index
  %thread_x = acc.par_width %c32 par_dim(#acc.par_dim<thread_x>)
  acc.kernel_environment {
    acc.compute_region launch(%arg1 = %thread_x) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c1024 = arith.constant 1024 : index
      scf.parallel (%i) = (%c0) to (%c1024) step (%c1) {
        scf.reduce
      } {acc.chunk_size = #acc.chunk_size<4>, acc.par_dims = #acc<par_dims[block_x, thread_x]>}
      acc.yield
    } <{origin = "acc.parallel"}> loc("file.f90":13:7)
  }
  return
}

// -----

// A CUDA Fortran kernel loop.
// CHECK: grid size (#acc.par_dim<block_x>) at loc("file.f90":14:{{[0-9]+}}): 10{{$}}
func.func @constant_tc_cuf() {
  acc.compute_region {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c1280 = arith.constant 1280 : index
    scf.parallel (%arg0) = (%c0) to (%c1280) step (%c1) {
      scf.reduce
    } {acc.par_dims = #acc<par_dims[block_x, thread_x]>}
    acc.yield
  } <{origin = "cuf.kernel", par_mapping = #acc.par_mapping<explicit>}> loc("file.f90":14:7)
  return
}

// -----

// A trip count passed into the kernel.
// CHECK: grid size (#acc.par_dim<block_x>) at loc("file.f90":20:{{[0-9]+}}): runtime{{$}}
func.func @runtime_tc(%n: index) {
  acc.compute_region ins(%arg1 = %n) : (index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    scf.parallel (%arg0) = (%c0) to (%arg1) step (%c1) {
      scf.reduce
    }
    acc.yield
  } <{origin = "acc.parallel"}> loc("file.f90":20:7)
  return
}

// -----

// A trip count the kernel computes from a value passed in.
// CHECK: grid size (#acc.par_dim<block_x>) at loc("file.f90":21:{{[0-9]+}}): runtime{{$}}
func.func @runtime_tc_computed(%n: index) {
  acc.compute_region ins(%arg1 = %n) : (index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %twice = arith.muli %arg1, %c2 : index
    %ub = arith.subi %twice, %c1 : index
    scf.parallel (%arg0) = (%c0) to (%ub) step (%c1) {
      scf.reduce
    }
    acc.yield
  } <{origin = "acc.parallel"}> loc("file.f90":21:7)
  return
}

// -----

// A constant trip count over a vector width known only at runtime.
// CHECK: grid size (#acc.par_dim<block_x>) at loc("file.f90":23:{{[0-9]+}}): runtime{{$}}
func.func @runtime_vector_width(%n: index) {
  %c2 = arith.constant 2 : index
  %nv = arith.muli %n, %c2 : index
  %thread_x = acc.par_width %nv par_dim(#acc.par_dim<thread_x>)
  acc.kernel_environment {
    acc.compute_region launch(%arg1 = %thread_x) {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c1024 = arith.constant 1024 : index
      scf.parallel (%i) = (%c0) to (%c1024) step (%c1) {
        scf.reduce
      } {acc.par_dims = #acc<par_dims[block_x, thread_x]>}
      acc.yield
    } <{origin = "acc.parallel"}> loc("file.f90":23:7)
  }
  return
}

// -----

// The trip count is read from memory the kernel writes first.
// CHECK: grid size (#acc.par_dim<block_x>) at loc("file.f90":30:{{[0-9]+}}): unknown trip count{{$}}
func.func @unhoistable_tc(%n: index) {
  acc.compute_region ins(%arg1 = %n) : (index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %alloca = memref.alloca() : memref<index>
    memref.store %arg1, %alloca[] : memref<index>
    %ub = memref.load %alloca[] : memref<index>
    scf.parallel (%arg0) = (%c0) to (%ub) step (%c1) {
      scf.reduce
    }
    acc.yield
  } <{origin = "acc.parallel"}> loc("file.f90":30:7)
  return
}

// -----

// The trip count is an element of an array.
// CHECK: grid size (#acc.par_dim<block_x>) at loc("file.f90":31:{{[0-9]+}}): unknown trip count{{$}}
func.func @unhoistable_element(%a: memref<4xindex>) {
  acc.compute_region ins(%arg1 = %a) : (memref<4xindex>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %ub = memref.load %arg1[%c1] : memref<4xindex>
    scf.parallel (%arg0) = (%c0) to (%ub) step (%c1) {
      scf.reduce
    }
    acc.yield
  } <{origin = "acc.parallel"}> loc("file.f90":31:7)
  return
}

// -----

// The trip count is the index of an enclosing sequential loop.
// CHECK: grid size (#acc.par_dim<block_x>) at loc("file.f90":32:{{[0-9]+}}): unknown trip count{{$}}
func.func @unhoistable_loop_index(%n: index) {
  acc.compute_region ins(%arg1 = %n) : (index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    scf.for %k = %c0 to %arg1 step %c1 {
      scf.parallel (%arg0) = (%c0) to (%k) step (%c1) {
        scf.reduce
      }
    }
    acc.yield
  } <{origin = "acc.parallel"}> loc("file.f90":32:7)
  return
}

// -----

// The two kernels of one source line are reported separately.
// CHECK: grid size (#acc.par_dim<block_x>) at loc("file.f90":40:{{[0-9]+}}): 10{{$}}
// CHECK: grid size (#acc.par_dim<block_x>) at loc("file.f90":40:{{[0-9]+}}): runtime{{$}}
func.func @same_line(%n: index) {
  acc.compute_region {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c1280 = arith.constant 1280 : index
    scf.parallel (%arg0) = (%c0) to (%c1280) step (%c1) {
      scf.reduce
    }
    acc.yield
  } <{origin = "acc.kernels", par_mapping = #acc.par_mapping<descriptive>}> loc("file.f90":40:7)
  acc.compute_region ins(%arg1 = %n) : (index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    scf.parallel (%arg0) = (%c0) to (%arg1) step (%c1) {
      scf.reduce
    }
    acc.yield
  } <{origin = "acc.kernels", par_mapping = #acc.par_mapping<descriptive>}> loc("file.f90":40:7)
  return
}
