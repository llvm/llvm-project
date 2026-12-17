// RUN: mlir-translate -verify-diagnostics -split-input-file -mlir-to-llvmir %s

llvm.func @type_offset_memref() -> i64 {
  // expected-error @below {{cannot translate element type 'memref<i16>' to LLVM IR}}
  // expected-error @below {{LLVM Translation failed for operation: ptr.type_offset}}
  %0 = ptr.type_offset memref<i16> : i64
  llvm.return %0 : i64
}

// -----

llvm.func @type_offset_memref_llvm_address_space() -> i32 {
  // expected-error @below {{cannot translate element type 'memref<12xf64, #llvm.address_space<0>>' to LLVM IR}}
  // expected-error @below {{LLVM Translation failed for operation: ptr.type_offset}}
  %0 = ptr.type_offset memref<12xf64, #llvm.address_space<0>> : i32
  llvm.return %0 : i32
}
