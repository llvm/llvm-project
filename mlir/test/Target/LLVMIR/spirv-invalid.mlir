// RUN: mlir-translate -verify-diagnostics -split-input-file -mlir-to-llvmir %s

// expected-error @below {{'spirv.built_in' is only supported on 'llvm.mlir.global' operations}}
llvm.func @built_in_on_func() attributes {spirv.built_in = #spirv.built_in<GlobalInvocationId>} {
  llvm.return
}
