// RUN: mlir-opt %s -convert-func-to-llvm -verify-diagnostics -split-input-file

// Should not crash on unsupported types in function signatures.
func.func private @unsupported_signature() -> tensor<10 x i32>

// -----

func.func private @partially_supported_signature() -> (vector<10 x i32>, tensor<10 x i32>)


// -----

// Unranked memref arguments are rejected like ranked ones.
// expected-error@unknown{{conversion of memref memory space "foo" to integer address space failed. Consider adding memory space conversions.}}
func.func private @unranked_memref_callee(memref<*xf32, "foo">)
func.func @unranked_memref_bad_memory_space(%arg0: memref<*xf32, "foo">) {
  call @unranked_memref_callee(%arg0) : (memref<*xf32, "foo">) -> ()
  return
}

// -----

// expected-error@unknown{{conversion of memref memory space "foo" to integer address space failed. Consider adding memory space conversions.}}
func.func @unranked_memref_bad_memory_space_c_interface(%arg0: memref<*xf32, "foo">) attributes {llvm.emit_c_interface} {
  return
}
