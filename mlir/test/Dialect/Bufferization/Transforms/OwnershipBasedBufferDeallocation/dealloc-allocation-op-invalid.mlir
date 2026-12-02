// RUN: not mlir-opt -ownership-based-buffer-deallocation=allocation-op=memref.unknown \
// RUN:   %s 2>&1 | FileCheck %s --check-prefix=UNKNOWN

// The allocation operation is checked also where no function has a body.

// UNKNOWN: error: unknown allocation operation 'memref.unknown'

func.func private @declaration(memref<2xf32>)
