// RUN: mlir-opt %s --pass-pipeline="builtin.module(func.func(acc-compute-lowering{device-type=nvidia}))" | FileCheck %s

// Kernels are named after the enclosing function and the line of the construct;
// constructs on the same line get the same name, which the symbol table of the
// kernels later makes unique.

func.func private @bar()

func.func @foo_() {
  acc.parallel {
    func.call @bar() : () -> ()
    acc.yield
  } loc("a.f90":10:3)
  acc.serial {
    func.call @bar() : () -> ()
    acc.yield
  } loc("a.f90":20:3)
  acc.serial {
    func.call @bar() : () -> ()
    acc.yield
  } loc("a.f90":20:9)
  acc.parallel {
    func.call @bar() : () -> ()
    acc.yield
  } loc(unknown)
  // A fused location uses its last sub-location.
  acc.serial {
    func.call @bar() : () -> ()
    acc.yield
  } loc(fused["a.f90":1:1, "a.f90":30:3])
  // Code inlined into the function uses the line of the outermost call site.
  acc.serial {
    func.call @bar() : () -> ()
    acc.yield
  } loc(callsite("a.f90":5:9 at "a.f90":40:3))
  acc.serial {
    func.call @bar() : () -> ()
    acc.yield
  } loc(callsite("a.f90":5:9 at callsite("a.f90":8:3 at "a.f90":50:3)))
  return
}

// CHECK-LABEL: func.func @foo_
// CHECK: kernel_func_name = @foo_10,
// CHECK: kernel_func_name = @foo_20,
// CHECK: kernel_func_name = @foo_20,
// CHECK: kernel_func_name = @foo_30,
// CHECK: kernel_func_name = @foo_40,
// CHECK: kernel_func_name = @foo_50,
// CHECK-NOT: kernel_func_name
