// RUN: mlir-translate -mlir-to-llvmir %s | FileCheck %s --implicit-check-not=external_fn_l

// Test the device-side lowering of `declare target ... indirect` functions. A
// new global holding the address of the function is generated with protected
// visibility so the runtime can access it. A function marked `indirect = false`
// must not generate such a global.

module attributes {llvm.data_layout = "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8", llvm.target_triple = "amdgcn-amd-amdhsa", omp.is_target_device = true} {
  // CHECK: @[[ENTRY:__omp_offloading_[0-9a-z]+_[0-9a-z]+_indirect_fn_l[0-9]+]] = protected addrspace(1) constant ptr @indirect_fn
  llvm.func @indirect_fn() attributes {omp.declare_target = #omp.declaretarget<device_type = (any), capture_clause = (enter), indirect = true>} {
    llvm.return
  }

  // A declaration is preserved without registering an indirect offload entry.
  // CHECK: declare void @external_fn()
  llvm.func @external_fn() attributes {omp.declare_target = #omp.declaretarget<device_type = (any), capture_clause = (enter), indirect = true>}

  // A function marked `indirect = false` must not produce an indirect global.
  // CHECK-NOT: plain_fn_l
  llvm.func @plain_fn() attributes {omp.declare_target = #omp.declaretarget<device_type = (any), capture_clause = (enter)>} {
    llvm.return
  }
}
