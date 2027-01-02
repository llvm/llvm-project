// RUN: mlir-opt %s --cse | FileCheck %s

// The first active invocation can differ in ^bb1.
// CHECK-LABEL: @broadcast_first
spirv.func @broadcast_first(%value: i32, %cond: i1) -> i32 "None" {
  // CHECK: spirv.GroupNonUniformBroadcastFirst
  %0 = spirv.GroupNonUniformBroadcastFirst <Subgroup> %value : i32
  spirv.BranchConditional %cond, ^bb1, ^bb2(%0 : i32)
^bb1:
  // CHECK: %[[FIRST:.+]] = spirv.GroupNonUniformBroadcastFirst
  // CHECK: spirv.Branch ^{{.+}}(%[[FIRST]] : i32)
  %1 = spirv.GroupNonUniformBroadcastFirst <Subgroup> %value : i32
  spirv.Branch ^bb2(%1 : i32)
^bb2(%result: i32):
  spirv.ReturnValue %result : i32
}
