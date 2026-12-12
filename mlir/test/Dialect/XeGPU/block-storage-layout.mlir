// RUN: mlir-opt %s | mlir-opt | FileCheck %s

// CHECK: func.func private @prepacked_b(!xegpu.tensor_desc<32x64xf8E5M2, #xegpu.block_tdesc_attr<array_length = 2 : i64>, #xegpu.prepacked_vnni_layout, #xegpu.layout<
func.func private @prepacked_b(!xegpu.tensor_desc<32x64xf8E5M2, #xegpu.layout<lane_layout = [1, 16], lane_data = [4, 1]>, #xegpu.prepacked_vnni_layout, #xegpu.block_tdesc_attr<array_length = 2 : i64>>)

// CHECK: func.func private @stacked_scale_a(!xegpu.tensor_desc<2x64xf8E8M0FNU, #xegpu.stacked_scale_layout<columns_per_block = 8, columns_per_stack = 64, rows_per_block = 2>>)
func.func private @stacked_scale_a(!xegpu.tensor_desc<2x64xf8E8M0FNU, #xegpu.stacked_scale_layout<columns_per_block = 8, columns_per_stack = 64, rows_per_block = 2>>)

// CHECK: func.func private @permuted_scale_b(!xegpu.tensor_desc<4x64xf8E8M0FNU, #xegpu.stacked_scale_layout<columns_per_block = 16, columns_per_stack = 64, rows_per_block = 4, row_order = array<i64: 0, 2, 1, 3>>>)
func.func private @permuted_scale_b(!xegpu.tensor_desc<4x64xf8E8M0FNU, #xegpu.stacked_scale_layout<columns_per_block = 16, columns_per_stack = 64, rows_per_block = 4, row_order = array<i64: 0, 2, 1, 3>>>)
