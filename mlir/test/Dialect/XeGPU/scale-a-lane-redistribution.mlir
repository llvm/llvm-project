// RUN: mlir-opt %s --xevm-attach-target="chip=cri" --test-xegpu-sg-to-lane-distribute | FileCheck %s --implicit-check-not=memref.alloca --implicit-check-not=xegpu.store_matrix --implicit-check-not=xegpu.load_matrix

#contiguous = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 2]>
#replicated = #xegpu.layout<lane_layout = [1, 8], lane_data = [1, 1], order = [0, 1]>

gpu.module @xevm_module {
  // Both halves of the subgroup must gather from the same pair of source
  // lanes. Interleave the two gathered runs row by row.
  // CHECK-LABEL: gpu.func @unpack_and_shrink_scale_a
  // CHECK-COUNT-4: xegpu.lane_shuffle {{.*}} unpack
  // CHECK: %[[LANE:.*]] = gpu.lane_id
  // CHECK: %[[ID:.*]] = arith.index_cast %[[LANE]] : index to i32
  // CHECK: %[[HALF:.*]] = arith.constant 8 : i32
  // CHECK: %[[LOW:.*]] = arith.remui %[[ID]], %[[HALF]] : i32
  // CHECK: %[[HIGH:.*]] = arith.addi %[[LOW]], %[[HALF]] : i32
  // CHECK: %[[WIDTH:.*]] = arith.constant 16 : i32
  // CHECK: gpu.shuffle idx %[[WORD0:[a-zA-Z0-9_]+]], %[[LOW]], %[[WIDTH]] : i32
  // CHECK-NEXT: {{.*}}gpu.shuffle idx %[[WORD0]], %[[HIGH]], %[[WIDTH]] : i32
  // CHECK: gpu.shuffle idx %[[WORD1:[a-zA-Z0-9_]+]], %[[LOW]], %[[WIDTH]] : i32
  // CHECK-NEXT: {{.*}}gpu.shuffle idx %[[WORD1]], %[[HIGH]], %[[WIDTH]] : i32
  // CHECK: %[[SCALE:.*]] = vector.shuffle %{{.*}}, %{{.*}} [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15] : vector<8xf8E8M0FNU>, vector<8xf8E8M0FNU>
  // CHECK: vector.shape_cast %[[SCALE]] : vector<16xf8E8M0FNU> to vector<4x4xf8E8M0FNU>
  gpu.func @unpack_and_shrink_scale_a() {
    %scales = "test.some_op"() : () -> vector<4x32xf8E8M0FNU>
    %result = xegpu.convert_layout %scales <{input_layout = #contiguous, target_layout = #replicated}> : vector<4x32xf8E8M0FNU>
    gpu.return
  }

  // A two-byte fragment is padded to a word for the shuffles; only its two
  // real bytes from each owner may reach the result.
  // CHECK-LABEL: gpu.func @unpack_and_shrink_one_scale_row
  // CHECK: xegpu.lane_shuffle {{.*}} unpack
  // CHECK: %[[PADDED:.*]] = vector.insert_strided_slice {{.*}} : vector<2xf8E8M0FNU> into vector<4xf8E8M0FNU>
  // CHECK: vector.bitcast %[[PADDED]] : vector<4xf8E8M0FNU> to vector<1xi32>
  // CHECK: gpu.shuffle idx
  // CHECK: gpu.shuffle idx
  // CHECK-COUNT-2: vector.extract_strided_slice {{.*}} sizes = [2], strides = [1] : vector<4xf8E8M0FNU> to vector<2xf8E8M0FNU>
  // CHECK: %[[SCALE:.*]] = vector.shuffle %{{.*}}, %{{.*}} [0, 2, 1, 3] : vector<2xf8E8M0FNU>, vector<2xf8E8M0FNU>
  // CHECK: vector.shape_cast %[[SCALE]] : vector<4xf8E8M0FNU> to vector<1x4xf8E8M0FNU>
  gpu.func @unpack_and_shrink_one_scale_row() {
    %scales = "test.some_op"() : () -> vector<1x32xf8E8M0FNU>
    %result = xegpu.convert_layout %scales <{input_layout = #contiguous, target_layout = #replicated}> : vector<1x32xf8E8M0FNU>
    gpu.return
  }
}
