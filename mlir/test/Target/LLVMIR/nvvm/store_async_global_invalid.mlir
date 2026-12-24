// RUN: mlir-translate -verify-diagnostics -split-input-file -mlir-to-llvmir %s

llvm.func @st_async_global_invalid_scope(%addr: !llvm.ptr<1>, %value: i32) {
  // expected-error @below {{'scope' must be gpu or sys, but got 'scope' = cta}}
  nvvm.store.async.global %addr, %value scope = cta : !llvm.ptr<1>, i32
  llvm.return
}

// -----

llvm.func @st_async_global_mmio_non_sys(%addr: !llvm.ptr<1>, %value: i32) {
  // expected-error @below {{'scope' must be sys when 'mmio' is set, but got 'scope' = gpu}}
  nvvm.store.async.global %addr, %value scope = gpu mmio = true : !llvm.ptr<1>, i32
  llvm.return
}

// -----

llvm.func @st_async_global_mmio_multimem(%addr: !llvm.ptr<1>, %value: i32) {
  // expected-error @below {{'multimem' must not be set when 'mmio' is set}}
  nvvm.store.async.global %addr, %value scope = sys mmio = true multimem = true : !llvm.ptr<1>, i32
  llvm.return
}
