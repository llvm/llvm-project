// RUN: mlir-opt %s -split-input-file -verify-diagnostics \
// RUN:   -test-op-deferred-rules="max-shared-memory=1024 max-alignment=16"

func.func @within_limits() {
  test.rules_alloc_shared <{alignment = 16 : i64, size = 1024 : i64}>
  return
}

// -----

func.func @shared_memory() {
  // expected-error @below {{requested 2048 bytes of shared memory, but the device has 1024}}
  test.rules_alloc_shared <{size = 2048 : i64}>
  return
}

// -----

func.func @alignment() {
  // expected-error @below {{failed to verify that 'alignment' is supported by the device}}
  test.rules_alloc_shared <{alignment = 32 : i64, size = 64 : i64}>
  return
}
