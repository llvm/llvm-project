// RUN: mlir-opt -verify-diagnostics -ownership-based-buffer-deallocation \
// RUN:   -split-input-file %s

func.func private @cond() -> i1

// A break nested in an scf.if skips the deallocation of buffers owned by the
// loop body, which is not supported.
func.func @break_through_if(%m: memref<4xf32>) -> memref<4xf32> {
  %r = scf.loop token(%o) iter_args(%a = %m) : memref<4xf32> -> memref<4xf32> {
    %n = memref.alloc() : memref<4xf32>
    %d = func.call @cond() : () -> i1
    scf.if %d {
      // expected-error @below {{region exits targeting a non-parent operation are not supported by ownership-based buffer deallocation}}
      scf.break [%o] %n : memref<4xf32>
    }
    scf.continue [%o] %n : memref<4xf32>
  }
  return %r : memref<4xf32>
}
