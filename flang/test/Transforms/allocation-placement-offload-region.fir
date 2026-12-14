// Test that -fstack-arrays is not honored inside an offload region (an OpenACC
// compute construct, a cuf.kernel loop or a gpu.launch): the region
// runs on the device stack, which is far smaller than the host one, so its
// runtime-sized temporaries stay on the heap while the same allocation in host
// code goes on the stack. The size based part of the policy still applies, so
// a small constant-size temporary goes on the device stack.

// RUN: fir-opt --allocation-placement %s | FileCheck %s

module attributes {fir.allocation_policy =
                       #fir.allocation_policy<stack_arrays = true,
                           small_array_threshold = 1024,
                           total_stack_limit = 4194304>,
                   fir.defaultkind = "a1c4d8i4l4r4", fir.kindmap = "",
                   dlti.dl_spec = #dlti.dl_spec<f80 = dense<128> : vector<2xi64>, i64 = dense<64> : vector<2xi64>, !llvm.struct<()> = dense<[8, 64]> : vector<2xi64>, f128 = dense<128> : vector<2xi64>, f64 = dense<64> : vector<2xi64>, f16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, !llvm.ptr = dense<64> : vector<4xi64>, "dlti.stack_alignment" = 128 : i64, "dlti.legal_int_widths" = array<i32: 8, 16, 32, 64>, "dlti.mangling_mode" = "e", "dlti.endianness" = "little">} {

// CHECK-LABEL: func.func @dynamic_temp_in_host_code
// CHECK: fir.alloca !fir.array<?xi32>, %{{.*}}
// CHECK-NOT: fir.allocmem
func.func @dynamic_temp_in_host_code(%n: index) {
  %c0 = arith.constant 0 : index
  %v = arith.constant 0 : i32
  %0 = fir.allocmem !fir.array<?xi32>, %n
  %r = fir.convert %0 : (!fir.heap<!fir.array<?xi32>>) -> !fir.ref<!fir.array<?xi32>>
  %e = fir.coordinate_of %r, %c0 : (!fir.ref<!fir.array<?xi32>>, index) -> !fir.ref<i32>
  fir.store %v to %e : !fir.ref<i32>
  fir.freemem %0 : !fir.heap<!fir.array<?xi32>>
  return
}

// CHECK-LABEL: func.func @dynamic_temp_in_acc_kernels
// CHECK: acc.kernels {
// CHECK-NEXT: fir.allocmem !fir.array<?xi32>, %{{.*}}
// CHECK: fir.freemem
// CHECK-NOT: fir.alloca
func.func @dynamic_temp_in_acc_kernels(%n: index) {
  %c0 = arith.constant 0 : index
  %v = arith.constant 0 : i32
  acc.kernels {
    %0 = fir.allocmem !fir.array<?xi32>, %n
    %r = fir.convert %0 : (!fir.heap<!fir.array<?xi32>>) -> !fir.ref<!fir.array<?xi32>>
    %e = fir.coordinate_of %r, %c0 : (!fir.ref<!fir.array<?xi32>>, index) -> !fir.ref<i32>
    fir.store %v to %e : !fir.ref<i32>
    fir.freemem %0 : !fir.heap<!fir.array<?xi32>>
    acc.terminator
  }
  return
}

// CHECK-LABEL: func.func @dynamic_temp_in_acc_parallel
// CHECK: acc.parallel {
// CHECK-NEXT: fir.allocmem !fir.array<?xi32>, %{{.*}}
// CHECK: fir.freemem
// CHECK-NOT: fir.alloca
func.func @dynamic_temp_in_acc_parallel(%n: index) {
  %c0 = arith.constant 0 : index
  %v = arith.constant 0 : i32
  acc.parallel {
    %0 = fir.allocmem !fir.array<?xi32>, %n
    %r = fir.convert %0 : (!fir.heap<!fir.array<?xi32>>) -> !fir.ref<!fir.array<?xi32>>
    %e = fir.coordinate_of %r, %c0 : (!fir.ref<!fir.array<?xi32>>, index) -> !fir.ref<i32>
    fir.store %v to %e : !fir.ref<i32>
    fir.freemem %0 : !fir.heap<!fir.array<?xi32>>
    acc.yield
  }
  return
}

// CHECK-LABEL: func.func @dynamic_temp_in_acc_serial
// CHECK: acc.serial {
// CHECK-NEXT: fir.allocmem !fir.array<?xi32>, %{{.*}}
// CHECK: fir.freemem
// CHECK-NOT: fir.alloca
func.func @dynamic_temp_in_acc_serial(%n: index) {
  %c0 = arith.constant 0 : index
  %v = arith.constant 0 : i32
  acc.serial {
    %0 = fir.allocmem !fir.array<?xi32>, %n
    %r = fir.convert %0 : (!fir.heap<!fir.array<?xi32>>) -> !fir.ref<!fir.array<?xi32>>
    %e = fir.coordinate_of %r, %c0 : (!fir.ref<!fir.array<?xi32>>, index) -> !fir.ref<i32>
    fir.store %v to %e : !fir.ref<i32>
    fir.freemem %0 : !fir.heap<!fir.array<?xi32>>
    acc.yield
  }
  return
}

// CHECK-LABEL: func.func @dynamic_temp_in_cuf_kernel
// CHECK: cuf.kernel
// CHECK-NEXT: fir.allocmem !fir.array<?xi32>, %{{.*}}
// CHECK: fir.freemem
// CHECK-NOT: fir.alloca
func.func @dynamic_temp_in_cuf_kernel(%n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c1_i32 = arith.constant 1 : i32
  %v = arith.constant 0 : i32
  cuf.kernel<<<%c1_i32, %c1_i32>>> (%i : index) = (%c1 : index) to (%n : index) step (%c1 : index) {
    %0 = fir.allocmem !fir.array<?xi32>, %n
    %r = fir.convert %0 : (!fir.heap<!fir.array<?xi32>>) -> !fir.ref<!fir.array<?xi32>>
    %e = fir.coordinate_of %r, %c0 : (!fir.ref<!fir.array<?xi32>>, index) -> !fir.ref<i32>
    fir.store %v to %e : !fir.ref<i32>
    fir.freemem %0 : !fir.heap<!fir.array<?xi32>>
    "fir.end"() : () -> ()
  }
  return
}

// A runtime-sized alloca inside a gpu.launch is moved to the heap: the launch
// body runs on the device as well.
// CHECK-LABEL: func.func @dynamic_alloca_in_gpu_launch
// CHECK: gpu.launch
// CHECK: fir.allocmem !fir.array<?xi32>, %{{.*}}
// CHECK: fir.freemem
// CHECK-NOT: fir.alloca
func.func @dynamic_alloca_in_gpu_launch(%n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %v = arith.constant 0 : i32
  gpu.launch blocks(%bx, %by, %bz) in (%sbx = %c1, %sby = %c1, %sbz = %c1)
             threads(%tx, %ty, %tz) in (%stx = %c1, %sty = %c1, %stz = %c1) {
    %0 = fir.alloca !fir.array<?xi32>, %n
    %e = fir.coordinate_of %0, %c0 : (!fir.ref<!fir.array<?xi32>>, index) -> !fir.ref<i32>
    fir.store %v to %e : !fir.ref<i32>
    gpu.terminator
  }
  return
}

// <10xi32> is 40 bytes, under the 1024 byte threshold: the size based policy
// still puts it on the (device) stack.
// CHECK-LABEL: func.func @small_temp_in_acc_parallel
// CHECK: acc.parallel {
// CHECK-NEXT: fir.alloca !fir.array<10xi32>
// CHECK-NOT: fir.allocmem
func.func @small_temp_in_acc_parallel() {
  %c0 = arith.constant 0 : index
  %v = arith.constant 0 : i32
  acc.parallel {
    %0 = fir.allocmem !fir.array<10xi32>
    %r = fir.convert %0 : (!fir.heap<!fir.array<10xi32>>) -> !fir.ref<!fir.array<10xi32>>
    %e = fir.coordinate_of %r, %c0 : (!fir.ref<!fir.array<10xi32>>, index) -> !fir.ref<i32>
    fir.store %v to %e : !fir.ref<i32>
    fir.freemem %0 : !fir.heap<!fir.array<10xi32>>
    acc.yield
  }
  return
}

}
