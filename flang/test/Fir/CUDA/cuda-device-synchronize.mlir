// RUN: fir-opt --split-input-file --cuf-convert-late %s | FileCheck %s

// Host: the runtime decides whether waiting for the device is allowed.
func.func @host() {
  cuf.device_synchronize
  return
}

// CHECK-LABEL: func.func @host
// CHECK: fir.call @_FortranACUFCleanupSynchronize() : () -> ()
// CHECK-NOT: cuf.device_synchronize

// -----

// Device code does not wait for the device.
gpu.module @cuda_device_mod {
  gpu.func @dev() {
    cuf.device_synchronize
    gpu.return
  }
}

// CHECK-LABEL: gpu.func @dev
// CHECK-NOT: fir.call
// CHECK-NOT: cuf.device_synchronize
// CHECK: gpu.return

// -----

func.func @device_proc() attributes {cuf.proc_attr = #cuf.cuda_proc<device>} {
  cuf.device_synchronize
  return
}

// CHECK-LABEL: func.func @device_proc
// CHECK-NOT: fir.call
// CHECK-NOT: cuf.device_synchronize
// CHECK: return
