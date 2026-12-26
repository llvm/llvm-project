// RUN: mlir-opt-fuzzer %s -ignore_remaining_args=1 --pipeline=rdv-privatize-cse 2>&1 | FileCheck %s

// `symbol-privatize` asks every symbol in the module to become private. The
// wasmssa symbol setter refuses that change with an error diagnostic and
// leaves the IR untouched, so the pipeline succeeds and the output still
// verifies. A benign refusal under a succeeding pipeline is not a finding.
// CHECK: Running
// CHECK-NOT: pass reported an error but the pipeline succeeded
// CHECK-NOT: post-pipeline verification failed
module {
  wasmssa.memory @mem1 !wasmssa<limit[512:]>
}
