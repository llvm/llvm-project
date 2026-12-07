// REQUIRES: asserts, host-supports-amdgpu
// RUN: mlir-opt %s --gpu-module-to-binary="format=llvm toolkit=%S/StubInputs/rocm" \
// RUN:   -debug-only=serialize-to-llvm -o /dev/null 2>&1 | FileCheck %s

// Check the `__oclc_ISA_version` control variable in the offload LLVM IR. The
// call to an `__ocml_` function makes the serializer add the control variables
// and link the (stub) device library from `Inputs/rocm`. `O = 0` keeps the
// otherwise unused control variable.

module attributes {gpu.container_module} {
  // CHECK-LABEL: LLVM IR for module: "gfx908"
  // CHECK: @__oclc_ISA_version = {{.*}} constant i32 9008
  gpu.module @gfx908 [#rocdl.target<O = 0, chip = "gfx908">] {
    llvm.func @__ocml_exp_f32(f32) -> f32
    llvm.func @kernel(%arg0: f32) attributes {gpu.kernel, rocdl.kernel} {
      %0 = llvm.call @__ocml_exp_f32(%arg0) : (f32) -> f32
      llvm.return
    }
  }

  // CHECK-LABEL: LLVM IR for module: "gfx90a"
  // CHECK: @__oclc_ISA_version = {{.*}} constant i32 9010
  gpu.module @gfx90a [#rocdl.target<O = 0, chip = "gfx90a">] {
    llvm.func @__ocml_exp_f32(f32) -> f32
    llvm.func @kernel(%arg0: f32) attributes {gpu.kernel, rocdl.kernel} {
      %0 = llvm.call @__ocml_exp_f32(%arg0) : (f32) -> f32
      llvm.return
    }
  }

  // CHECK-LABEL: LLVM IR for module: "gfx942"
  // CHECK: @__oclc_ISA_version = {{.*}} constant i32 9402
  gpu.module @gfx942 [#rocdl.target<O = 0, chip = "gfx942">] {
    llvm.func @__ocml_exp_f32(f32) -> f32
    llvm.func @kernel(%arg0: f32) attributes {gpu.kernel, rocdl.kernel} {
      %0 = llvm.call @__ocml_exp_f32(%arg0) : (f32) -> f32
      llvm.return
    }
  }

  // CHECK-LABEL: LLVM IR for module: "gfx950"
  // CHECK: @__oclc_ISA_version = {{.*}} constant i32 9500
  gpu.module @gfx950 [#rocdl.target<O = 0, chip = "gfx950">] {
    llvm.func @__ocml_exp_f32(f32) -> f32
    llvm.func @kernel(%arg0: f32) attributes {gpu.kernel, rocdl.kernel} {
      %0 = llvm.call @__ocml_exp_f32(%arg0) : (f32) -> f32
      llvm.return
    }
  }

  // CHECK-LABEL: LLVM IR for module: "gfx1030"
  // CHECK: @__oclc_ISA_version = {{.*}} constant i32 10300
  gpu.module @gfx1030 [#rocdl.target<O = 0, chip = "gfx1030">] {
    llvm.func @__ocml_exp_f32(f32) -> f32
    llvm.func @kernel(%arg0: f32) attributes {gpu.kernel, rocdl.kernel} {
      %0 = llvm.call @__ocml_exp_f32(%arg0) : (f32) -> f32
      llvm.return
    }
  }

  // CHECK-LABEL: LLVM IR for module: "gfx1100"
  // CHECK: @__oclc_ISA_version = {{.*}} constant i32 11000
  gpu.module @gfx1100 [#rocdl.target<O = 0, chip = "gfx1100">] {
    llvm.func @__ocml_exp_f32(f32) -> f32
    llvm.func @kernel(%arg0: f32) attributes {gpu.kernel, rocdl.kernel} {
      %0 = llvm.call @__ocml_exp_f32(%arg0) : (f32) -> f32
      llvm.return
    }
  }

  // CHECK-LABEL: LLVM IR for module: "gfx1201"
  // CHECK: @__oclc_ISA_version = {{.*}} constant i32 12001
  gpu.module @gfx1201 [#rocdl.target<O = 0, chip = "gfx1201">] {
    llvm.func @__ocml_exp_f32(f32) -> f32
    llvm.func @kernel(%arg0: f32) attributes {gpu.kernel, rocdl.kernel} {
      %0 = llvm.call @__ocml_exp_f32(%arg0) : (f32) -> f32
      llvm.return
    }
  }

  // CHECK-LABEL: LLVM IR for module: "gfx1250"
  // CHECK: @__oclc_ISA_version = {{.*}} constant i32 12500
  gpu.module @gfx1250 [#rocdl.target<O = 0, chip = "gfx1250">] {
    llvm.func @__ocml_exp_f32(f32) -> f32
    llvm.func @kernel(%arg0: f32) attributes {gpu.kernel, rocdl.kernel} {
      %0 = llvm.call @__ocml_exp_f32(%arg0) : (f32) -> f32
      llvm.return
    }
  }
}
