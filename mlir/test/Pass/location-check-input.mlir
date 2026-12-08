// Unknown locations present before the first pass are reported as input, not
// against a pass.
// RUN: mlir-opt %s --mlir-check-locations -o /dev/null 2>&1 \
// RUN:   -pass-pipeline='builtin.module(func.func(canonicalize))' | FileCheck %s

// CHECK: location-check-input.mlir:[[@LINE+2]]:1: remark: location check: the input has 1 operation(s) and 1 block argument(s) with unknown location; first: 'test.one_region_op' in 'func.func'
// CHECK-NOT: location check
func.func @foo() {
  "test.one_region_op"() ({
  ^bb0(%arg0: i32 loc(unknown)):
    "test.return"() : () -> () loc("name_only")
  }) : () -> () loc(unknown)
  return loc(fused[unknown, "named"])
}
