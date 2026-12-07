// RUN: mlir-opt -xevm-attach-target='chip=cri' -xegpu-insert-prefetch -split-input-file -verify-diagnostics %s

gpu.module @test {
  gpu.func @invalid_placement(%src: memref<256x1024xf16>, %m: index) kernel {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %c1024 = arith.constant 1024 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for %k = %c0 to %c1024 step %c32 {
      // expected-error @below {{expected xegpu.prefetch_placement to be "before_load" or "loop_top"}}
      %v = xegpu.load_nd %desc[%m, %k] {xegpu.prefetch_placement = "early"} : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
      "test.use"(%v) : (vector<32x32xf16>) -> ()
    } {xegpu.prefetch_distance = 1 : i64}
    gpu.return
  }
}

// -----

gpu.module @test {
  gpu.func @invalid_load_distance(%src: memref<256x1024xf16>, %ub: index) kernel {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %desc = xegpu.create_nd_tdesc %src : memref<256x1024xf16> -> !xegpu.tensor_desc<32x32xf16>
    scf.for %k = %c0 to %ub step %c32 {
      // expected-error @below {{expected xegpu.prefetch_distance to be an i64}}
      %v = xegpu.load_nd %desc[0, %k] {xegpu.prefetch_distance = "off"} : !xegpu.tensor_desc<32x32xf16> -> vector<32x32xf16>
    } {xegpu.prefetch_distance = 1 : i64}
    gpu.return
  }
}

// -----

func.func @invalid_loop_distance(%lb: index, %ub: index, %step: index) {
  // expected-error @below {{expected xegpu.prefetch_distance to be an i64}}
  scf.for %iv = %lb to %ub step %step {
  } {xegpu.prefetch_distance = 1 : ui64}
  return
}
