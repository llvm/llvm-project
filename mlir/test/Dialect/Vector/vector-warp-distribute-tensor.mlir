// RUN: mlir-opt %s --test-vector-warp-distribute="hoist-uniform distribute-transfer-write propagate-distribution" \
// RUN:   --canonicalize | FileCheck %s

// The write to a tensor is yielded, so it cannot be moved out of the warp op.
// CHECK-LABEL: func.func @negative_warp_propagate_write_tensor(
//       CHECK:   gpu.warp_execute_on_lane_0(%{{.*}})[32] -> (tensor<4096xf32>) {
//       CHECK:     %[[W:.*]] = vector.transfer_write {{.*}} : vector<4096xf32>, tensor<4096xf32>
//       CHECK:     gpu.yield %[[W]] : tensor<4096xf32>
func.func @negative_warp_propagate_write_tensor(%laneid: index, %dest: tensor<4096xf32>) -> tensor<4096xf32> {
  %c0 = arith.constant 0 : index
  %r = gpu.warp_execute_on_lane_0(%laneid)[32] -> (tensor<4096xf32>) {
    %0 = "test.some_def_0"() : () -> (vector<4096xf32>)
    %1 = vector.transfer_write %0, %dest[%c0] : vector<4096xf32>, tensor<4096xf32>
    gpu.yield %1 : tensor<4096xf32>
  }
  return %r : tensor<4096xf32>
}
