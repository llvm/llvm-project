// REQUIRES: asserts
// RUN: mlir-runner %s --debug-only=jit-runner -mattr=+foo_bar -e entry -entry-point-result=void 2>&1 | FileCheck %s --check-prefixes=MATTR
// RUN: not mlir-runner %s --debug-only=jit-runner -march=bar_foo -e entry -entry-point-result=void 2>&1 | FileCheck %s --check-prefixes=MARCH
// RUN: mlir-runner %s --debug-only=jit-runner -O0 -e entry -entry-point-result=void 2>&1 | FileCheck %s --check-prefix=O0
// RUN: mlir-runner %s --debug-only=jit-runner -O3 -e entry -entry-point-result=void 2>&1 | FileCheck %s --check-prefix=O3
// XFAIL: system-aix

// Verify that command line args do affect the configuration

// MATTR: Features = 
// MATTR-SAME: +foo_bar

// MARCH: Failed to create a TargetMachine for the host
// MARCH-NEXT: No available targets are compatible with triple "bar_foo-{{.*}}"

// O0: Optimization Level = None
// O3: Optimization Level = Aggressive

llvm.func @entry() -> () {
  llvm.return
}
