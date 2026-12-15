// The reproducer holds the IR before the passes run.
// RUN: mlir-opt %s -symbol-dce --mlir-generate-reproducer=%t.repro -o %t.out
// RUN: FileCheck %s --check-prefix=PRE < %t.repro
// RUN: FileCheck %s --check-prefix=POST < %t.out
// RUN: mlir-opt %t.repro -run-reproducer -o %t.replayed
// RUN: diff %t.out %t.replayed

// The reproducer is written even when the pipeline fails.
// RUN: not mlir-opt %s -pass-pipeline='builtin.module(func.func(test-pass-failure))' --mlir-generate-reproducer=%t.fail -o %t.null
// RUN: FileCheck %s --check-prefix=FAIL < %t.fail

// The reproducer records the configuration of the pass manager.
// RUN: mlir-opt %s -symbol-dce --mlir-disable-threading --verify-each=0 --mlir-generate-reproducer=%t.cfg -o %t.null
// RUN: FileCheck %s --check-prefix=CFG < %t.cfg

// An empty filename doesn't enable the reproducer generation.
// RUN: mlir-opt %s -symbol-dce --mlir-generate-reproducer= -o %t.null

// PRE: func.func private @dead
// PRE: pipeline: "builtin.module(symbol-dce)"
// PRE: disable_threading: false
// PRE: verify_each: true
// POST-NOT: @dead
// POST: func.func @live
// FAIL: func.func private @dead
// FAIL: pipeline: "builtin.module(func.func(test-pass-failure
// CFG: disable_threading: true
// CFG: verify_each: false
func.func private @dead() {
  return
}
func.func @live() {
  return
}
