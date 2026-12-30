// RUN: mlir-opt %s --split-input-file --verify-diagnostics --acc-offload-registration | FileCheck %s

// A GPU module whose kernel is launched from an acc.kernel_environment gets
// the offload packager, and its kernel a host entry function.

// CHECK-LABEL: module attributes {gpu.container_module}
// CHECK: func.func @foo()
// CHECK: gpu.module @acc_gpu_module<#acc.offload_packager>
// CHECK: gpu.func @foo_acc_kernel_3() kernel
// CHECK: gpu.module @other_module {
// CHECK: gpu.func @other_kernel() kernel
// CHECK: llvm.func internal @foo_acc_kernel_3() attributes {acc.offload_entry} {
// CHECK-NEXT: llvm.return
// CHECK-NOT: @helper
// CHECK-NOT: @other_kernel
module attributes {gpu.container_module} {
  func.func @foo() {
    %c1 = arith.constant 1 : index
    acc.kernel_environment {
      gpu.launch_func @acc_gpu_module::@foo_acc_kernel_3
          blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1)
    }
    gpu.launch_func @other_module::@other_kernel
        blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1)
    return
  }
  gpu.module @acc_gpu_module {
    gpu.func @foo_acc_kernel_3() kernel {
      gpu.return
    }
    gpu.func @helper() {
      gpu.return
    }
  }
  gpu.module @other_module {
    gpu.func @other_kernel() kernel {
      gpu.return
    }
  }
}

// -----

// Another offloading handler on a GPU module launched from an
// acc.kernel_environment is replaced by the offload packager.

// CHECK-LABEL: module attributes {gpu.container_module}
// CHECK: gpu.module @acc_gpu_module<#acc.offload_packager>
// CHECK: llvm.func internal @baz_acc_kernel() attributes {acc.offload_entry}
module attributes {gpu.container_module} {
  func.func @baz() {
    %c1 = arith.constant 1 : index
    acc.kernel_environment {
      gpu.launch_func @acc_gpu_module::@baz_acc_kernel
          blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1)
    }
    return
  }
  gpu.module @acc_gpu_module <#gpu.select_object<0>> {
    gpu.func @baz_acc_kernel() kernel {
      gpu.return
    }
  }
}

// -----

// Without an OpenACC kernel launch, an existing default GPU module gets the
// offload packager.

// CHECK-LABEL: module {
// CHECK: gpu.module @acc_gpu_module<#acc.offload_packager> {
// CHECK-NEXT: gpu.func @routine()
// CHECK-NOT: acc.offload_entry
module {
  gpu.module @acc_gpu_module {
    gpu.func @routine() {
      gpu.return
    }
  }
}

// -----

// Without any GPU module, an empty default GPU module with the offload packager
// is created.

// CHECK-LABEL: module attributes {gpu.container_module}
// CHECK: func.func @host()
// CHECK: gpu.module @acc_gpu_module<#acc.offload_packager> {
// CHECK-NEXT: }
// CHECK-NOT: acc.offload_entry
module {
  func.func @host() {
    return
  }
}

// -----

// A host symbol that has the name of a kernel is an error.

module attributes {gpu.container_module} {
  // expected-error @below {{host symbol 'bar_acc_kernel' conflicts with the OpenACC kernel of that name}}
  func.func @bar_acc_kernel() {
    return
  }
  func.func @bar() {
    %c1 = arith.constant 1 : index
    acc.kernel_environment {
      gpu.launch_func @acc_gpu_module::@bar_acc_kernel
          blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1)
    }
    return
  }
  gpu.module @acc_gpu_module {
    gpu.func @bar_acc_kernel() kernel {
      gpu.return
    }
  }
}
