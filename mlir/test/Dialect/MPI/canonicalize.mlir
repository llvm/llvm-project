// RUN: mlir-opt %s -canonicalize | mlir-opt | FileCheck %s

module <{dlti = #dlti.map<"MPI:comm_world_size" = 12, "MPI:comm_world_rank" = 5>}> {
  // CHECK-LABEL: func.func @mpi_test
  func.func @mpi_test(%ref : memref<100xf32>) -> (i32, i32) {
    %comm = mpi.comm_world : !mpi.comm
    // CHECK: [[s:%.*]] = arith.constant 12 : i32
    %sz = mpi.comm_size(%comm) : i32
    // CHECK: [[r:%.*]] = arith.constant 5 : i32
    %rk = mpi.comm_rank(%comm) : i32
    // CHECK: return [[s]], [[r]] : i32, i32
    return %sz, %rk : i32, i32
  }

  // The wait has to stay, the receive buffer is only valid after it.
  // CHECK-LABEL: func.func @mpi_wait_unused_retval
  func.func @mpi_wait_unused_retval(%ref : memref<1xi32>, %tag : i32, %src : i32) -> i32 {
    %c0 = arith.constant 0 : index
    %comm = mpi.comm_world : !mpi.comm
    // CHECK: [[req:%.*]] = mpi.irecv
    %req = mpi.irecv(%ref, %tag, %src, %comm) : memref<1xi32>, i32, i32 -> !mpi.request
    // CHECK-NEXT: mpi.wait([[req]])
    mpi.wait(%req) : !mpi.request
    // CHECK-NEXT: memref.load
    %v = memref.load %ref[%c0] : memref<1xi32>
    return %v : i32
  }
}
