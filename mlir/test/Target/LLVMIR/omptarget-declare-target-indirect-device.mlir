// RUN: mlir-translate -mlir-to-llvmir %s | FileCheck %s --implicit-check-not=external_fn_l

// Test the device-side lowering of `declare target ... indirect` functions. A
// new global holding the address of the function is generated with protected
// visibility so the runtime can access it. A function marked `indirect = false`
// must not generate such a global.

module attributes {
  dlti.dl_spec = #dlti.dl_spec<
    i8 = dense<8> : vector<2xi64>,
    i16 = dense<16> : vector<2xi64>,
    i32 = dense<32> : vector<2xi64>,
    i64 = dense<64> : vector<2xi64>,
    f16 = dense<16> : vector<2xi64>,
    f32 = dense<32> : vector<2xi64>,
    f64 = dense<64> : vector<2xi64>,
    f128 = dense<128> : vector<2xi64>,
    !llvm.ptr = dense<64> : vector<4xi64>,
    !llvm.ptr<1> = dense<64> : vector<4xi64>,
    !llvm.ptr<2> = dense<32> : vector<4xi64>,
    !llvm.ptr<3> = dense<32> : vector<4xi64>,
    !llvm.ptr<4> = dense<64> : vector<4xi64>,
    !llvm.ptr<5> = dense<32> : vector<4xi64>,
    !llvm.ptr<6> = dense<32> : vector<4xi64>,
    !llvm.ptr<7> = dense<[160, 256, 256, 32]> : vector<4xi64>,
    "llvm.pointer_properties.7" = {unstable},
    !llvm.ptr<8> = dense<[128, 128, 128, 48]> : vector<4xi64>,
    "llvm.pointer_properties.8" = {unstable},
    "llvm.vector_alignment.16" = array<i64: 16, 16>,
    "llvm.vector_alignment.24" = array<i64: 32, 32>,
    "llvm.vector_alignment.32" = array<i64: 32, 32>,
    "llvm.vector_alignment.48" = array<i64: 64, 64>,
    "llvm.vector_alignment.96" = array<i64: 128, 128>,
    "llvm.vector_alignment.192" = array<i64: 256, 256>,
    "llvm.vector_alignment.256" = array<i64: 256, 256>,
    "llvm.vector_alignment.512" = array<i64: 512, 512>,
    "llvm.vector_alignment.1024" = array<i64: 1024, 1024>,
    "llvm.vector_alignment.2048" = array<i64: 2048, 2048>,
    !llvm.struct<()> = dense<[8, 64]> : vector<2xi64>,
    "dlti.endianness" = "little",
    "dlti.global_memory_space" = 1 : ui64,
    "dlti.alloca_memory_space" = 5 : ui64,
    "dlti.stack_alignment" = 32 : i64,
    "dlti.legal_int_widths" = array<i32: 32, 64>
  >,
  llvm.target_triple = "amdgcn-amd-amdhsa", omp.is_target_device = true
} {
  // CHECK: @[[ENTRY:__omp_offloading_[0-9a-z]+_[0-9a-z]+_indirect_fn_l[0-9]+]] = protected addrspace(1) constant ptr @indirect_fn
  llvm.func @indirect_fn() attributes {omp.declare_target = #omp.declaretarget<device_type = any, capture_clause = enter, indirect = true>} {
    llvm.return
  }

  // A declaration is preserved without registering an indirect offload entry.
  // CHECK: declare void @external_fn()
  llvm.func @external_fn() attributes {omp.declare_target = #omp.declaretarget<device_type = any, capture_clause = enter, indirect = true>}

  // A function marked `indirect = false` must not produce an indirect global.
  // CHECK-NOT: plain_fn_l
  llvm.func @plain_fn() attributes {omp.declare_target = #omp.declaretarget<device_type = any, capture_clause = enter>} {
    llvm.return
  }
}
