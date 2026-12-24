// RUN: mlir-opt -xevm-attach-target='chip=cri' -test-xegpu-propagate-layouts="layout-kind=inst" -split-input-file %s | FileCheck %s


// CHECK-LABEL: func.func @load_store_no_array_len(
// CHECK-SAME: %[[ARG0:[0-9a-zA-Z]+]]: memref<8x32xf32>, %[[ARG1:[0-9a-zA-Z]+]]: memref<8x32xf32>) {
// CHECK: %[[CST:.*]] = arith.constant dense<0.000000e+00> : vector<8x16xf32>
// CHECK: %[[TDESC_SRC:.*]] = xegpu.create_nd_tdesc %[[ARG0]] : memref<8x32xf32> -> !xegpu.tensor_desc<8x32xf32, #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>>
// CHECK: %[[TDESC_DST:.*]] = xegpu.create_nd_tdesc %[[ARG1]] : memref<8x32xf32> -> !xegpu.tensor_desc<8x32xf32, #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>>
// CHECK: xegpu.prefetch_nd %[[TDESC_SRC]][0, 0] <{l1_hint = #xegpu.cache_hint<cached>, l2_hint = #xegpu.cache_hint<uncached>, layout = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>}> :
// CHECK-SAME: !xegpu.tensor_desc<8x32xf32, #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>>
// CHECK: %[[LOADED:.*]] = xegpu.load_nd %0[0, 0] <{layout = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>}>
// CHECK-SAME: !xegpu.tensor_desc<8x32xf32, #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>> -> vector<8x32xf32>
// CHECK: xegpu.store_nd %[[LOADED]], %[[TDESC_DST]][0, 0] <{layout = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>}> : vector<8x32xf32>, !xegpu.tensor_desc<8x32xf32, #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>>
gpu.module @test {
// Although the uArch allows 8x32 inst data using block count (or array_len),
// it is up to optimization passes to decide on the block count usage.
func.func @load_store_no_array_len(%arg0: memref<8x32xf32>, %arg1: memref<8x32xf32>) {
  %cst = arith.constant dense<0.000000e+00> : vector<8x16xf32>
  %0 = xegpu.create_nd_tdesc %arg0 : memref<8x32xf32> -> !xegpu.tensor_desc<8x32xf32>
  %1 = xegpu.create_nd_tdesc %arg1 : memref<8x32xf32> -> !xegpu.tensor_desc<8x32xf32>
  xegpu.prefetch_nd %0[0, 0] <{l1_hint = #xegpu.cache_hint<cached>, l2_hint = #xegpu.cache_hint<uncached>}> : !xegpu.tensor_desc<8x32xf32>
  %2 = xegpu.load_nd %0[0, 0]  : !xegpu.tensor_desc<8x32xf32> -> vector<8x32xf32>
  xegpu.store_nd %2, %1[0, 0]  : vector<8x32xf32>, !xegpu.tensor_desc<8x32xf32>
  return
}
}

// -----

// CHECK-LABEL: func.func @dpas_f16(
// CHECK-SAME: %[[ARG0:[0-9a-zA-Z]+]]: memref<8x16xf16>, %[[ARG1:[0-9a-zA-Z]+]]: memref<16x16xf16>, %[[ARG2:[0-9a-zA-Z]+]]: memref<8x16xf32>) {
// CHECK: %[[CST:.*]] = arith.constant {layout_result_0 = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>} dense<0.000000e+00> : vector<8x16xf32>
// CHECK: %[[T0:.*]] = xegpu.create_nd_tdesc %[[ARG0]] : memref<8x16xf16> -> !xegpu.tensor_desc<8x16xf16, #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>
// CHECK: %[[T1:.*]] = xegpu.create_nd_tdesc %[[ARG1]] : memref<16x16xf16> -> !xegpu.tensor_desc<16x16xf16, #xegpu.layout<inst_data = [16, 16], lane_layout = [1, 16], lane_data = [2, 1]>>
// CHECK: %[[T2:.*]] = xegpu.load_nd %[[T0]][0, 0] <{layout = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>}> :
// CHECK-SAME: !xegpu.tensor_desc<8x16xf16, #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>> -> vector<8x16xf16>
// CHECK: %[[T3:.*]] = xegpu.load_nd %[[T1]][0, 0] <{layout = #xegpu.layout<inst_data = [16, 16], lane_layout = [1, 16], lane_data = [2, 1]>}> :
// CHECK-SAME: !xegpu.tensor_desc<16x16xf16, #xegpu.layout<inst_data = [16, 16], lane_layout = [1, 16], lane_data = [2, 1]>> -> vector<16x16xf16>
// CHECK: %[[T4:.*]] = xegpu.dpas %[[T2]], %[[T3]], %[[CST]] <{layout_a = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>, layout_b = #xegpu.layout<inst_data = [16, 16], lane_layout = [1, 16], lane_data = [2, 1]>, layout_cd = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>}> :
// CHECK-SAME: vector<8x16xf16>, vector<16x16xf16>, vector<8x16xf32> -> vector<8x16xf32>
// CHECK: %[[T5:.*]] = xegpu.create_nd_tdesc %[[ARG2]] : memref<8x16xf32> -> !xegpu.tensor_desc<8x16xf32, #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>
// CHECK: xegpu.store_nd %[[T4]], %[[T5]][0, 0] <{layout = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>}> : vector<8x16xf32>, !xegpu.tensor_desc<8x16xf32, #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>>
gpu.module @test {
func.func @dpas_f16(%arg0: memref<8x16xf16>, %arg1: memref<16x16xf16>, %arg2: memref<8x16xf32>) {
  %c0 = arith.constant 0 : index
  %cst = arith.constant dense<0.000000e+00> : vector<8x16xf32>
  %0 = xegpu.create_nd_tdesc %arg0 : memref<8x16xf16> -> !xegpu.tensor_desc<8x16xf16>
  %1 = xegpu.create_nd_tdesc %arg1 : memref<16x16xf16> -> !xegpu.tensor_desc<16x16xf16>
  %2 = xegpu.load_nd %0[0, 0]  : !xegpu.tensor_desc<8x16xf16> -> vector<8x16xf16>
  %3 = xegpu.load_nd %1[0, 0]  : !xegpu.tensor_desc<16x16xf16> -> vector<16x16xf16>
  %4 = xegpu.dpas %2, %3, %cst : vector<8x16xf16>, vector<16x16xf16>, vector<8x16xf32> -> vector<8x16xf32>
  %5 = xegpu.create_nd_tdesc %arg2 : memref<8x16xf32> -> !xegpu.tensor_desc<8x16xf32>
  xegpu.store_nd %4, %5[0, 0]  : vector<8x16xf32>, !xegpu.tensor_desc<8x16xf32>
  return
}
}

// -----
gpu.module @test_kernel {
  gpu.func @elementwise_with_inst_data_only(%A: memref<1024x1024xf16>, %B: memref<1024x1024xf16>, %C: memref<1024x1024xf16>) {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %c1024 = arith.constant 1024 : index
    %block_id_x = gpu.block_id x
    %block_id_y = gpu.block_id y
    %m = arith.muli %block_id_x, %c32 : index

    %a_tdesc = xegpu.create_nd_tdesc %A : memref<1024x1024xf16> -> !xegpu.tensor_desc<16x32xf16>
    %b_tdesc = xegpu.create_nd_tdesc %B : memref<1024x1024xf16> -> !xegpu.tensor_desc<16x32xf16>
    %c_tdesc = xegpu.create_nd_tdesc %C : memref<1024x1024xf16> -> !xegpu.tensor_desc<16x32xf16>

    scf.for %k = %c0 to %c1024 step %c32 {
      //CHECK: xegpu.load_nd {{.*}} <{layout = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>}> :
      //CHECK-SAME: !xegpu.tensor_desc<16x32xf16, #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>> -> vector<16x32xf16>
      %a = xegpu.load_nd %a_tdesc[0, %k] : !xegpu.tensor_desc<16x32xf16> -> vector<16x32xf16>
      %b = xegpu.load_nd %b_tdesc[0, %k] : !xegpu.tensor_desc<16x32xf16> -> vector<16x32xf16>

      //CHECK-COUNT: arith.addf {{.*}} {layout_result_0 = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>} : vector<16x32xf16>
      %c = arith.addf %a, %b : vector<16x32xf16>

      //CHECK-COUNT: xegpu.store_nd {{.*}} : vector<16x32xf16>, !xegpu.tensor_desc<16x32xf16, #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>>
      xegpu.store_nd %c, %c_tdesc[0, %k] : vector<16x32xf16>, !xegpu.tensor_desc<16x32xf16>
    }
    gpu.return
  }
}

// -----
gpu.module @test_kernel {
  gpu.func @elementwise_with_inst_data_12(%A: memref<1024x1024xf16>, %B: memref<1024x1024xf16>, %C: memref<1024x1024xf16>) {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %c1024 = arith.constant 1024 : index
    %block_id_x = gpu.block_id x
    %block_id_y = gpu.block_id y
    %m = arith.muli %block_id_x, %c32 : index

    %a_tdesc = xegpu.create_nd_tdesc %A : memref<1024x1024xf16> -> !xegpu.tensor_desc<12x32xf16>
    %b_tdesc = xegpu.create_nd_tdesc %B : memref<1024x1024xf16> -> !xegpu.tensor_desc<12x32xf16>
    %c_tdesc = xegpu.create_nd_tdesc %C : memref<1024x1024xf16> -> !xegpu.tensor_desc<12x32xf16>

    scf.for %k = %c0 to %c1024 step %c32 {
      //CHECK: xegpu.load_nd {{.*}} <{layout = #xegpu.layout<inst_data = [4, 16], lane_layout = [1, 16], lane_data = [1, 1]>}> :
      //CHECK-SAME: !xegpu.tensor_desc<12x32xf16, #xegpu.layout<inst_data = [4, 16], lane_layout = [1, 16], lane_data = [1, 1]>> -> vector<12x32xf16>
      %a = xegpu.load_nd %a_tdesc[0, %k] : !xegpu.tensor_desc<12x32xf16> -> vector<12x32xf16>
      %b = xegpu.load_nd %b_tdesc[0, %k] : !xegpu.tensor_desc<12x32xf16> -> vector<12x32xf16>

      //CHECK-COUNT: arith.addf {{.*}} {layout_result_0 = #xegpu.layout<inst_data = [4, 16], lane_layout = [1, 16], lane_data = [1, 1]>} : vector<12x32xf16>
      %c = arith.addf %a, %b : vector<12x32xf16>

      //CHECK-COUNT: xegpu.store_nd {{.*}} : vector<12x32xf16>, !xegpu.tensor_desc<12x32xf16, #xegpu.layout<inst_data = [4, 16], lane_layout = [1, 16], lane_data = [1, 1]>>
      xegpu.store_nd %c, %c_tdesc[0, %k] : vector<12x32xf16>, !xegpu.tensor_desc<12x32xf16>
    }
    gpu.return
  }
}

// -----
// Matrix stores derive contiguous run lengths from the mem_desc memory layout.
// A run contains elements next to each other in memory.
// The 64-wide row-major store writes four adjacent f32 elements per lane.
// Column-major rows have separated addresses, so that store writes one element.
gpu.module @test {
// CHECK-LABEL: func.func @store_matrix(
// CHECK-SAME: %[[ARG0:[0-9a-zA-Z]+]]: !xegpu.mem_desc<16x64xf16>,
// CHECK: %{{.*}} = arith.constant {layout_result_0 = #xegpu.layout<inst_data = [1, 16], lane_layout = [1, 16], lane_data = [1, 1]>} dense<0.000000e+00> : vector<16x16xf16>
// CHECK: xegpu.store_matrix %{{.*}}, %{{.*}}[0, 0] <{layout = #xegpu.layout<inst_data = [1, 64], lane_layout = [1, 16], lane_data = [1, 4]>}> : vector<16x64xf32>, !xegpu.mem_desc<16x64xf32>
// CHECK: xegpu.store_matrix %{{.*}}, %{{.*}}[0, 0] <{layout = #xegpu.layout<inst_data = [1, 16], lane_layout = [1, 16], lane_data = [1, 1]>}> : vector<16x64xf32>, !xegpu.mem_desc<16x64xf32, #xegpu.mem_layout<stride = [1, 16]>>
func.func @store_matrix(%arg0: !xegpu.mem_desc<16x64xf16>,
    %row: !xegpu.mem_desc<16x64xf32>,
    %col: !xegpu.mem_desc<16x64xf32, #xegpu.mem_layout<stride = [1, 16]>>) {
  %cst = arith.constant dense<0.0000> : vector<16x16xf16>
  xegpu.store_matrix %cst, %arg0[8, 8]: vector<16x16xf16>, !xegpu.mem_desc<16x64xf16>
  %ones = arith.constant dense<1.0> : vector<16x64xf32>
  xegpu.store_matrix %ones, %row[0, 0] : vector<16x64xf32>, !xegpu.mem_desc<16x64xf32>
  xegpu.store_matrix %ones, %col[0, 0]
      : vector<16x64xf32>, !xegpu.mem_desc<16x64xf32, #xegpu.mem_layout<stride = [1, 16]>>

  return
}
}

// TODO: colaesce_chunksize tests should be adjusted when we enable colasce optimization
// -----
gpu.module @test {
// CHECK-LABEL: func.func @load_matrix_with_coalesce_chunksize(
// CHECK-SAME: %[[ARG0:[0-9a-zA-Z]+]]: memref<2048x512xf32>, %[[ARG1:[0-9a-zA-Z]+]]: memref<2048x512xf32>)
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: %[[ALLOCA:.*]] = memref.alloca() : memref<128xf32, 3>
// CHECK: %[[MDESC:.*]] = xegpu.create_mem_desc %[[ALLOCA]] : memref<128xf32, 3> -> !xegpu.mem_desc<128xf32>
// CHECK: %[[LOAD:.*]] = xegpu.load_matrix %[[MDESC]][%[[C0]]] <{layout = #xegpu.layout<inst_data = [1], lane_layout = [1], lane_data = [1]>}> : !xegpu.mem_desc<128xf32>, index -> vector<16xf32>
// CHECK: %[[BCAST:.*]] = vector.broadcast %[[LOAD]] {layout_result_0 = #xegpu.layout<inst_data = [16, 8], lane_layout = [16, 1], lane_data = [1, 1], order = [0, 1]>} : vector<16xf32> to vector<16x16xf32>
// CHECK: %[[TRANS:.*]] = vector.transpose %[[BCAST]], [1, 0] {layout_result_0 = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>} : vector<16x16xf32> to vector<16x16xf32>
// CHECK: %[[EXP:.*]] = math.exp %[[TRANS]] {layout_result_0 = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>} : vector<16x16xf32>
// CHECK: %[[DIV:.*]] = arith.divf %[[EXP]], %[[TRANS]] {layout_result_0 = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>} : vector<16x16xf32>
// CHECK: %[[TDESC:.*]] = xegpu.create_nd_tdesc %[[ARG1]] : memref<2048x512xf32> -> !xegpu.tensor_desc<16x16xf32, #xegpu.block_tdesc_attr<boundary_check = false>, #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>>
// CHECK: xegpu.store_nd %[[DIV]], %[[TDESC]][%[[C0]], %[[C0]]] <{layout = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>}> : vector<16x16xf32>, !xegpu.tensor_desc<16x16xf32, #xegpu.block_tdesc_attr<boundary_check = false>, #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>>
func.func @load_matrix_with_coalesce_chunksize(%arg0: memref<2048x512xf32>, %arg1: memref<2048x512xf32>) {
  %c0 = arith.constant 0 : index
  %alloca = memref.alloca() : memref<128xf32, 3>
  %6 = xegpu.create_mem_desc %alloca : memref<128xf32, 3> -> !xegpu.mem_desc<128xf32>
  %13 = xegpu.load_matrix %6[%c0] : !xegpu.mem_desc<128xf32>, index -> vector<16xf32>
  %14 = vector.broadcast %13 : vector<16xf32> to vector<16x16xf32>
  %15 = vector.transpose %14, [1, 0] : vector<16x16xf32> to vector<16x16xf32>
  %17 = math.exp %15 : vector<16x16xf32>
  %18 = arith.divf %17, %15 : vector<16x16xf32>
  %22 = xegpu.create_nd_tdesc %arg1 : memref<2048x512xf32> -> !xegpu.tensor_desc<16x16xf32, #xegpu.block_tdesc_attr<boundary_check = false>>
  xegpu.store_nd %18, %22[%c0, %c0]  : vector<16x16xf32>, !xegpu.tensor_desc<16x16xf32, #xegpu.block_tdesc_attr<boundary_check = false>>
  return
}
}

// -----
gpu.module @test {
// CHECK-LABEL: func.func @scatter_ops_coalesce_chunksize(
// CHECK-SAME: %[[ARG0:[0-9a-zA-Z]+]]: memref<512xf32>) {
// CHECK: %{{.*}} = arith.constant {layout_result_0 = #xegpu.layout<inst_data = [1, 32], lane_layout = [1, 16], lane_data = [1, 2]>} dense<true> : vector<16x32xi1>
// CHECK: %{{.*}} = vector.broadcast %{{.*}} {layout_result_0 = #xegpu.layout<inst_data = [1, 32], lane_layout = [1, 16], lane_data = [1, 2]>} : vector<32xindex> to vector<16x32xindex>
// CHECK: %[[LOAD:.*]] = xegpu.load %[[ARG0]][%{{.*}}], %{{.*}} <{contiguity = 32 : i64, layout = #xegpu.layout<inst_data = [1, 32], lane_layout = [1, 16], lane_data = [1, 2]>}> :
// CHECK-SAME: memref<512xf32>, vector<16x32xindex>, vector<16x32xi1> -> vector<16x32xf32>
// CHECK: xegpu.store %[[LOAD]], %[[ARG0]][%{{.*}}], %{{.*}} <{contiguity = 32 : i64, layout = #xegpu.layout<inst_data = [1, 32], lane_layout = [1, 16], lane_data = [1, 2]>}> :
// CHECK-SAME: vector<16x32xf32>, memref<512xf32>, vector<16x32xindex>, vector<16x32xi1>
func.func @scatter_ops_coalesce_chunksize(%src: memref<512xf32>) {
  %1 = arith.constant dense<1>: vector<16x32xi1>
  %step = vector.step : vector<32xindex>
  %offset = vector.broadcast %step : vector<32xindex> to vector<16x32xindex>
  %3 = xegpu.load %src[%offset], %1
      : memref<512xf32>, vector<16x32xindex>, vector<16x32xi1> -> vector<16x32xf32>
  xegpu.store %3, %src[%offset], %1 <{layout = #xegpu.layout<inst_data = [1, 32]>}>
      : vector<16x32xf32>, memref<512xf32>, vector<16x32xindex>, vector<16x32xi1>
  return
}
}

// -----
gpu.module @test {
// CHECK-LABEL: func.func @load_gather_with_coalesce_chunksize(
// CHECK-SAME: %[[ARG0:[0-9a-zA-Z]+]]: memref<8x16xf16>, %[[ARG1:[0-9a-zA-Z]+]]: memref<256xf16>, %[[ARG2:[0-9a-zA-Z]+]]: memref<8x16xf32>) {
// CHECK: %[[OFFSET:.*]] = arith.constant {layout_result_0 = #xegpu.layout<inst_data = [16, 1], lane_layout = [16, 1], lane_data = [1, 1]>}
// CHECK-SAME:  dense<0> : vector<16x16xindex>
// CHECK-NEXT: %[[MASK:.*]] = arith.constant {layout_result_0 = #xegpu.layout<inst_data = [16, 1], lane_layout = [16, 1], lane_data = [1, 1]>} dense<true> : vector<16x16xi1>
// CHECK-NEXT: %{{.*}} = xegpu.load %arg1[%[[OFFSET]]], %[[MASK]] <{layout = #xegpu.layout<inst_data = [16, 1], lane_layout = [16, 1], lane_data = [1, 1]>}> : memref<256xf16>, vector<16x16xindex>, vector<16x16xi1> -> vector<16x16xf16>
func.func @load_gather_with_coalesce_chunksize(%arg0: memref<8x16xf16>, %arg1: memref<256xf16>, %arg2: memref<8x16xf32>) {
  %c0 = arith.constant 0 : index
  %0 = xegpu.create_nd_tdesc %arg0 : memref<8x16xf16> -> !xegpu.tensor_desc<8x16xf16>
  %1 = xegpu.load_nd %0[0, 0]  : !xegpu.tensor_desc<8x16xf16> -> vector<8x16xf16>
  %offset = arith.constant dense<0> : vector<16x16xindex>
  %mask = arith.constant dense<true> : vector<16x16xi1>
  %3 = xegpu.load %arg1[%offset], %mask
      : memref<256xf16>, vector<16x16xindex>, vector<16x16xi1> -> vector<16x16xf16>
  %4 = vector.transpose %3, [1, 0] : vector<16x16xf16> to vector<16x16xf16>
  %5 = xegpu.dpas %1, %4 : vector<8x16xf16>, vector<16x16xf16> -> vector<8x16xf32>
  %6 = xegpu.create_nd_tdesc %arg2 : memref<8x16xf32> -> !xegpu.tensor_desc<8x16xf32>
  xegpu.store_nd %5, %6[0, 0]  : vector<8x16xf32>, !xegpu.tensor_desc<8x16xf32>
  return
}
}

// -----

gpu.module @test {
// CHECK-LABEL: func.func @vector_shape_cast_expand_non_unit_dims(
// CHECK: %[[LOAD:.*]] = xegpu.load %arg0[%[[STEP:.*]]], %[[CST:.*]] <{contiguity = 1024 : i64, layout = #xegpu.layout<inst_data = [16], lane_layout = [16], lane_data = [1]>}> : memref<1024xf16>, vector<1024xindex>, vector<1024xi1> -> vector<1024xf16>
// CHECK: %[[CAST:.*]] = vector.shape_cast %[[LOAD]] {layout_result_0 = #xegpu.layout<inst_data = [1, 1, 16], lane_layout = [1, 1, 16], lane_data = [1, 1, 1]>} : vector<1024xf16> to vector<8x8x16xf16>
// CHECK: %[[CST_0:.*]] = arith.constant {layout_result_0 = #xegpu.slice<#xegpu.layout<inst_data = [1, 1, 16], lane_layout = [1, 1, 16], lane_data = [1, 1, 1]>, dims = [0]>} dense<0.000000e+00> : vector<8x16xf16>
// CHECK: %[[CST_1:.*]] = arith.constant {layout_result_0 = #xegpu.slice<#xegpu.layout<inst_data = [1, 16], lane_layout = [1, 16], lane_data = [1, 1]>, dims = [0]>} dense<0.000000e+00> : vector<16xf16>
// CHECK: %[[REDUCE_0:.*]] = vector.multi_reduction <add>, %[[CAST]], %[[CST_0]] {layout_result_0 = #xegpu.slice<#xegpu.layout<inst_data = [1, 1, 16], lane_layout = [1, 1, 16], lane_data = [1, 1, 1]>, dims = [0]>} [0] : vector<8x8x16xf16> to vector<8x16xf16>
// CHECK: %[[REDUCE_1:.*]] = vector.multi_reduction <add>, %[[REDUCE_0]], %[[CST_1]] {layout_result_0 = #xegpu.slice<#xegpu.layout<inst_data = [1, 16], lane_layout = [1, 16], lane_data = [1, 1]>, dims = [0]>} [0] : vector<8x16xf16> to vector<16xf16>
func.func @vector_shape_cast_expand_non_unit_dims(%arg0: memref<1024xf16>, %arg1: memref<16xf16>) {
    %cst = arith.constant dense<true> : vector<1024xi1>
    %0 = vector.step : vector<1024xindex>
    %1 = xegpu.load %arg0[%0], %cst  : memref<1024xf16>, vector<1024xindex>, vector<1024xi1> -> vector<1024xf16>
    %2 = vector.shape_cast %1 : vector<1024xf16> to vector<8x8x16xf16>
    %cst_0 = arith.constant dense<0.000000e+00> : vector<8x16xf16>
    %cst_1 = arith.constant dense<0.000000e+00> : vector<16xf16>
    %3 = vector.multi_reduction <add>, %2, %cst_0 [0] : vector<8x8x16xf16> to vector<8x16xf16>
    %4 = vector.multi_reduction <add>, %3, %cst_1 [0] : vector<8x16xf16> to vector<16xf16>
    %cst_2 = arith.constant dense<true> : vector<16xi1>
    %cst_3 = arith.constant dense<1> : vector<16xindex>
    xegpu.store %4, %arg1[%cst_3], %cst_2 <{layout = #xegpu.layout<inst_data = [16]>}> : vector<16xf16>, memref<16xf16>, vector<16xindex>, vector<16xi1>
    return
  }
}

// -----
gpu.module @test {
// CHECK-LABEL: func.func @vector_2d_reduction_with_fractional_subgroup_size(
// CHECK: %[[ReduceVal:.*]] = vector.multi_reduction <add>, %[[Val:.*]], %[[CST:.*]] {layout_result_0 = #xegpu.slice<#xegpu.layout<inst_data = [1, 1, 1], lane_layout = [1, 1, 1], lane_data = [1, 1, 1]>, dims = [1, 2]>} [1, 2] : vector<1x16x1xf16> to vector<1xf16>
func.func @vector_2d_reduction_with_fractional_subgroup_size(%arg0: memref<1024xf16>, %arg1: memref<16xf16>) {
    %cst = arith.constant dense<true> : vector<16xi1>
    %0 = vector.step : vector<16xindex>
    %1 = xegpu.load %arg0[%0], %cst  : memref<1024xf16>, vector<16xindex>, vector<16xi1> -> vector<16xf16>
    %2 = vector.shape_cast %1 : vector<16xf16> to vector<1x16x1xf16>
    %cst_0 = arith.constant dense<0.000000e+00> : vector<1xf16>
    %4 = vector.multi_reduction <add>, %2, %cst_0 [1, 2] : vector<1x16x1xf16> to vector<1xf16>
    %cst_2 = arith.constant dense<true> : vector<1xi1>
    %cst_3 = arith.constant dense<1> : vector<1xindex>
    xegpu.store %4, %arg1[%cst_3], %cst_2 <{layout = #xegpu.slice<#xegpu.layout<inst_data = [1, 1, 16]>, dims = [1, 2]>}> : vector<1xf16>, memref<16xf16>, vector<1xindex>, vector<1xi1>
    return
  }
}

// -----
gpu.module @test {
// CHECK-LABEL: func.func @vector_2d_reduction_with_fractional_subgroup_size_1x4x1(
// CHECK: %[[ReduceVal:.*]] = vector.multi_reduction <add>, %[[Val:.*]], %[[CST:.*]] {layout_result_0 = #xegpu.slice<#xegpu.layout<inst_data = [1, 1, 4], lane_layout = [1, 1, 4], lane_data = [1, 1, 1]>, dims = [1, 2]>} [1, 2] : vector<1x16x4xf16> to vector<1xf16>
func.func @vector_2d_reduction_with_fractional_subgroup_size_1x4x1(%arg0: memref<1024xf16>, %arg1: memref<16xf16>) {
    %cst = arith.constant dense<true> : vector<64xi1>
    %0 = vector.step : vector<64xindex>
    %1 = xegpu.load %arg0[%0], %cst  : memref<1024xf16>, vector<64xindex>, vector<64xi1> -> vector<64xf16>
    %2 = vector.shape_cast %1 : vector<64xf16> to vector<1x16x4xf16>
    %cst_0 = arith.constant dense<0.000000e+00> : vector<1xf16>
    %4 = vector.multi_reduction <add>, %2, %cst_0 [1, 2] : vector<1x16x4xf16> to vector<1xf16>
    %cst_2 = arith.constant dense<true> : vector<1xi1>
    %cst_3 = arith.constant dense<1> : vector<1xindex>
    xegpu.store %4, %arg1[%cst_3], %cst_2 <{layout = #xegpu.slice<#xegpu.layout<inst_data = [1, 1, 16]>, dims = [1, 2]>}> : vector<1xf16>, memref<16xf16>, vector<1xindex>, vector<1xi1>
    return
  }
}

// -----
gpu.module @test {
// CHECK-LABEL: func.func @vector_shape_cast_expand_and_merge(
// Consecutive step offsets let the load match its consumer's per-lane element
// count.
// CHECK: %[[CST:.*]] = arith.constant {layout_result_0 = #xegpu.layout<inst_data = [32], lane_layout = [16], lane_data = [2]>} dense<true> : vector<256xi1>
// CHECK: %[[STEP:.*]] = vector.step {layout_result_0 = #xegpu.layout<inst_data = [32], lane_layout = [16], lane_data = [2]>} : vector<256xindex>
// CHECK: %[[LOAD:.*]] = xegpu.load %arg0[%[[STEP]]], %[[CST]] <{contiguity = 256 : i64, layout = #xegpu.layout<inst_data = [32], lane_layout = [16], lane_data = [2]>}> : memref<256xf16>, vector<256xindex>, vector<256xi1> -> vector<256xf16>
// CHECK: %[[CAST_0:.*]] = vector.shape_cast %[[LOAD]] {layout_result_0 = #xegpu.layout<inst_data = [1, 1, 32], lane_layout = [1, 1, 16], lane_data = [1, 1, 2]>} : vector<256xf16> to vector<2x4x32xf16>
// CHECK: %[[CAST_1:.*]] = vector.shape_cast %[[CAST_0]] {layout_result_0 = #xegpu.layout<inst_data = [1, 32], lane_layout = [1, 16], lane_data = [1, 2]>} : vector<2x4x32xf16> to vector<1x256xf16>
// CHECK: %[[CAST_2:.*]] = vector.shape_cast %[[CAST_1]] {layout_result_0 = #xegpu.layout<inst_data = [32], lane_layout = [16], lane_data = [2]>} : vector<1x256xf16> to vector<256xf16>
// CHECK: xegpu.store %[[CAST_2]], %arg1[%[[STEP]]], %[[CST]] <{contiguity = 256 : i64, layout = #xegpu.layout<inst_data = [32], lane_layout = [16], lane_data = [2]>}> : vector<256xf16>, memref<256xf16>, vector<256xindex>, vector<256xi1>
func.func @vector_shape_cast_expand_and_merge(%arg0: memref<256xf16>, %arg1: memref<256xf16>) {
    %cst = arith.constant dense<true> : vector<256xi1>
    %0 = vector.step : vector<256xindex>
    %1 = xegpu.load %arg0[%0], %cst : memref<256xf16>, vector<256xindex>, vector<256xi1> -> vector<256xf16>
    %2 = vector.shape_cast %1 : vector<256xf16> to vector<2x4x32xf16>

    %4 = vector.shape_cast %2 : vector<2x4x32xf16> to vector<1x256xf16>
    %5 = vector.shape_cast %4 : vector<1x256xf16> to vector<256xf16>
    xegpu.store %5, %arg1[%0], %cst <{layout = #xegpu.layout<inst_data = [32]>}> : vector<256xf16>, memref<256xf16>, vector<256xindex>, vector<256xi1>
    return
  }
}

// -----
gpu.module @test{
  // CHECK-LABEL: load_store_matrix
  // CHECK: xegpu.load_matrix %{{.*}} <{layout = #xegpu.layout<inst_data = [1, 1], lane_layout = [1, 1], lane_data = [1, 1]>}>
  // CHECK: xegpu.store_matrix %{{.*}} <{layout = #xegpu.layout<inst_data = [1, 1], lane_layout = [1, 1], lane_data = [1, 1]>}>
  func.func @load_store_matrix(%arg0: !xegpu.mem_desc<64x128xf32>, %arg1: i1) {
    %c0 = arith.constant 0 : index
    scf.if %arg1 {
      %0 = xegpu.load_matrix %arg0[%c0, %c0] : !xegpu.mem_desc<64x128xf32>, index, index -> vector<2x1xf32>
      xegpu.store_matrix %0, %arg0[%c0, %c0] : vector<2x1xf32>, !xegpu.mem_desc<64x128xf32>, index, index
    }
    return
  }
}

// -----
gpu.module @test{
  // CHECK-LABEL: broadcast_both_leadingdims_innerdims
  // CHECK: arith.constant {layout_result_0 = #xegpu.layout<inst_data = [1, 1, 1, 16], lane_layout = [1, 1, 1, 16], lane_data = [1, 1, 1, 1]>} dense<true> : vector<2x2x6x32xi1>
  // CHECK: arith.constant {layout_result_0 = #xegpu.layout<inst_data = [1, 1, 1, 16], lane_layout = [1, 1, 1, 16], lane_data = [1, 1, 1, 1]>} dense<1.000000e+00> : vector<2x2x6x32xf32>
  // CHECK: vector.step {layout_result_0 = #xegpu.slice<#xegpu.slice<#xegpu.layout<inst_data = [1, 1, 1, 1], lane_layout = [1, 1, 1, 16], lane_data = [1, 1, 1, 1]>, dims = [0, 1]>, dims = [1]>} : vector<6xindex>
  // CHECK: vector.shape_cast {{.*}} {layout_result_0 = #xegpu.slice<#xegpu.layout<inst_data = [1, 1, 1, 1], lane_layout = [1, 1, 1, 16], lane_data = [1, 1, 1, 1]>, dims = [0, 1]>} : vector<6xindex> to vector<6x1xindex>
  // CHECK: vector.broadcast {{.*}} {layout_result_0 = #xegpu.layout<inst_data = [1, 1, 1, 16], lane_layout = [1, 1, 1, 16], lane_data = [1, 1, 1, 1]>} : vector<6x1xindex> to vector<2x2x6x32xindex>
  gpu.func @broadcast_both_leadingdims_innerdims(%arg0: memref<32x2x192xf32>, %arg1: memref<32x2x192xf32>, %arg2: memref<32x2x192xf32>) kernel attributes {known_block_size = array<i32: 768, 1, 1>, known_grid_size = array<i32: 16, 1, 1>} {
    %cst = arith.constant dense<true> : vector<2x2x6x32xi1>
    %cst_0 = arith.constant dense<1.000000e+00> : vector<2x2x6x32xf32>
    %intptr = memref.extract_aligned_pointer_as_index %arg2 : memref<32x2x192xf32> -> index
    %0 = arith.index_cast %intptr : index to i64
    %1 = vector.step : vector<6xindex>
    %2 = vector.shape_cast %1 : vector<6xindex> to vector<6x1xindex>
    %3 = vector.broadcast %2 : vector<6x1xindex> to vector<2x2x6x32xindex>
    xegpu.store %cst_0, %0[%3], %cst <{layout = #xegpu.layout<inst_data = [1, 1, 1, 16]>}> : vector<2x2x6x32xf32>, i64, vector<2x2x6x32xindex>, vector<2x2x6x32xi1>
    gpu.return
  }
}

// -----
// CHECK-LABEL: gpu.func @shape_cast_collapse_dims_with_order
gpu.module @test_collapse_dims [#xevm.target<O = 3, chip = "pvc">] {
  gpu.func @shape_cast_collapse_dims_with_order(%arg0: memref<32x32xf32>) {
    // CHECK: %[[STEP:.*]] = vector.step {{.*}} : vector<1024xindex>
    %0 = vector.step : vector<1024xindex>

    // Shape cast from 1D to 2D triggers collapseDims in layout propagation
    // CHECK: %[[CAST:.*]] = vector.shape_cast %[[STEP]] {{.*}} : vector<1024xindex> to vector<32x32xindex>
    %1 = vector.shape_cast %0 : vector<1024xindex> to vector<32x32xindex>

    // Anchor the layout with a store operation
    %ptr = memref.extract_aligned_pointer_as_index %arg0 : memref<32x32xf32> -> index
    %ptr_i64 = arith.index_cast %ptr : index to i64
    %mask = arith.constant dense<true> : vector<32x32xi1>
    %data = arith.constant dense<0.0> : vector<32x32xf32>

    // CHECK: xegpu.store {{.*}} <{{{.*}}layout = #xegpu.layout<inst_data = [32, 32], lane_layout = [1, 16], lane_data = [1, 2]>{{.*}}}> :
    xegpu.store %data, %ptr_i64[%1], %mask <{
      layout = #xegpu.layout<inst_data = [32, 32], lane_layout = [1, 16], lane_data = [1, 2]>
    }> : vector<32x32xf32>, i64, vector<32x32xindex>, vector<32x32xi1>

    gpu.return
  }
}

// -----
gpu.module @test {
// CHECK-LABEL: func.func @bitcast_ui8_to_f4(
// CHECK-SAME: %[[ARG0:[0-9a-zA-Z]+]]: memref<256x32xui8>) {
// CHECK: %[[TDESC:.*]] = xegpu.create_nd_tdesc %[[ARG0]] : memref<256x32xui8> -> !xegpu.tensor_desc<256x32xui8, #xegpu.layout<inst_data = [32, 32], lane_layout = [1, 16], lane_data = [1, 2]>>
// CHECK: %[[LOAD:.*]] = xegpu.load_nd %[[TDESC]][0, 0] <{layout = #xegpu.layout<inst_data = [32, 32], lane_layout = [1, 16], lane_data = [1, 2]>}> :
// CHECK-SAME: !xegpu.tensor_desc<256x32xui8, #xegpu.layout<inst_data = [32, 32], lane_layout = [1, 16], lane_data = [1, 2]>> -> vector<256x32xui8>
// CHECK: %[[BC:.*]] = vector.bitcast %[[LOAD]] {layout_result_0 = #xegpu.layout<inst_data = [32, 64], lane_layout = [1, 16], lane_data = [1, 4]>} : vector<256x32xui8> to vector<256x64xf4E2M1FN>
// CHECK: xegpu.convert_layout %[[BC]]
// CHECK-SAME: <{target_layout = #xegpu.layout<inst_data = [32, 64], lane_layout = [1, 16], lane_data = [1, 4]>}>
// CHECK-SAME: : vector<256x64xf4E2M1FN>
func.func @bitcast_ui8_to_f4(%arg0: memref<256x32xui8>) {
  %0 = xegpu.create_nd_tdesc %arg0 : memref<256x32xui8> -> !xegpu.tensor_desc<256x32xui8>
  %1 = xegpu.load_nd %0[0, 0] : !xegpu.tensor_desc<256x32xui8> -> vector<256x32xui8>
  %2 = vector.bitcast %1 : vector<256x32xui8> to vector<256x64xf4E2M1FN>
  %3 = xegpu.convert_layout %2
     <{target_layout = #xegpu.layout<inst_data = [32, 64], lane_layout = [1, 16], lane_data = [1, 4]>}>
     : vector<256x64xf4E2M1FN>
  return
}
}

// -----
gpu.module @test {
// CHECK-LABEL: func.func @bitcast_ui16_to_f4(
// CHECK-SAME: %[[ARG0:[0-9a-zA-Z]+]]: memref<256x16xui16>) {
// CHECK: %[[TDESC:.*]] = xegpu.create_nd_tdesc %[[ARG0]] : memref<256x16xui16> -> !xegpu.tensor_desc<256x16xui16, #xegpu.layout<inst_data = [32, 16], lane_layout = [1, 16], lane_data = [1, 1]>>
// CHECK: %[[LOAD:.*]] = xegpu.load_nd %[[TDESC]][0, 0] <{layout = #xegpu.layout<inst_data = [32, 16], lane_layout = [1, 16], lane_data = [1, 1]>}> :
// CHECK-SAME: !xegpu.tensor_desc<256x16xui16, #xegpu.layout<inst_data = [32, 16], lane_layout = [1, 16], lane_data = [1, 1]>> -> vector<256x16xui16>
// CHECK: %[[BC:.*]] = vector.bitcast %[[LOAD]] {layout_result_0 = #xegpu.layout<inst_data = [32, 64], lane_layout = [1, 16], lane_data = [1, 4]>} : vector<256x16xui16> to vector<256x64xf4E2M1FN>
// CHECK: xegpu.convert_layout %[[BC]]
// CHECK-SAME: <{target_layout = #xegpu.layout<inst_data = [32, 64], lane_layout = [1, 16], lane_data = [1, 4]>}>
// CHECK-SAME: : vector<256x64xf4E2M1FN>
func.func @bitcast_ui16_to_f4(%arg0: memref<256x16xui16>) {
  %0 = xegpu.create_nd_tdesc %arg0 : memref<256x16xui16> -> !xegpu.tensor_desc<256x16xui16>
  %1 = xegpu.load_nd %0[0, 0] : !xegpu.tensor_desc<256x16xui16> -> vector<256x16xui16>
  %2 = vector.bitcast %1 : vector<256x16xui16> to vector<256x64xf4E2M1FN>
  %3 = xegpu.convert_layout %2
     <{target_layout = #xegpu.layout<inst_data = [32, 64], lane_layout = [1, 16], lane_data = [1, 4]>}>
     : vector<256x64xf4E2M1FN>
  return
}
}

// -----

// CHECK-LABEL: func.func @dpas_mx_f8e5m2
// CHECK-SAME: %[[ARG0:[0-9a-zA-Z]+]]: memref<16x1024xf8E5M2>, %[[ARG1:[0-9a-zA-Z]+]]: memref<1024x32xf8E5M2>, %[[ARG2:[0-9a-zA-Z]+]]: memref<16x32xbf16>
// CHECK-SAME: %[[ARG3:[0-9a-zA-Z]+]]: memref<16x32xf8E8M0FNU>, %[[ARG4:[0-9a-zA-Z]+]]: memref<32x32xf8E8M0FNU>
// CHECK: %[[CST:.*]] = arith.constant {layout_result_0 = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>} dense<0.000000e+00> : vector<16x32xbf16>
// CHECK: %[[T0:.*]] = xegpu.create_nd_tdesc %[[ARG0]] : memref<16x1024xf8E5M2> -> !xegpu.tensor_desc<16x1024xf8E5M2, #xegpu.layout<inst_data = [8, 32], lane_layout = [1, 16], lane_data = [1, 2]>>
// CHECK: %[[T1:.*]] = xegpu.create_nd_tdesc %[[ARG1]] : memref<1024x32xf8E5M2> -> !xegpu.tensor_desc<1024x32xf8E5M2, #xegpu.layout<inst_data = [32, 16], lane_layout = [1, 16], lane_data = [4, 1]>>
// CHECK: %[[T2:.*]] = xegpu.load_nd %[[T0]][0, 0] <{layout = #xegpu.layout<inst_data = [8, 32], lane_layout = [1, 16], lane_data = [1, 2]>}> :
// CHECK-SAME: !xegpu.tensor_desc<16x1024xf8E5M2, #xegpu.layout<inst_data = [8, 32], lane_layout = [1, 16], lane_data = [1, 2]>> -> vector<16x1024xf8E5M2>
// CHECK: %[[T3:.*]] = xegpu.load_nd %[[T1]][0, 0] <{layout = #xegpu.layout<inst_data = [32, 16], lane_layout = [1, 16], lane_data = [4, 1]>}> :
// CHECK-SAME: !xegpu.tensor_desc<1024x32xf8E5M2, #xegpu.layout<inst_data = [32, 16], lane_layout = [1, 16], lane_data = [4, 1]>> -> vector<1024x32xf8E5M2>
// CHECK: %[[T4:.*]] = xegpu.create_nd_tdesc %[[ARG3]] : memref<16x32xf8E8M0FNU> -> !xegpu.tensor_desc<16x32xf8E8M0FNU, #xegpu.layout<inst_data = [16, 32], lane_layout = [16, 1], lane_data = [1, 4], order = [0, 1]>>
// CHECK: %[[T5:.*]] = xegpu.load_nd %[[T4]][0, 0] <{layout = #xegpu.layout<inst_data = [16, 32], lane_layout = [16, 1], lane_data = [1, 4], order = [0, 1]>}> :
// CHECK-SAME: !xegpu.tensor_desc<16x32xf8E8M0FNU, #xegpu.layout<inst_data = [16, 32], lane_layout = [16, 1], lane_data = [1, 4], order = [0, 1]>> -> vector<16x32xf8E8M0FNU>
// CHECK: %[[T6:.*]] = xegpu.create_nd_tdesc %[[ARG4]] : memref<32x32xf8E8M0FNU> -> !xegpu.tensor_desc<32x32xf8E8M0FNU, #xegpu.layout<inst_data = [32, 16], lane_layout = [1, 16], lane_data = [4, 1]>>
// CHECK: %[[T7:.*]] = xegpu.load_nd %[[T6]][0, 0] <{layout = #xegpu.layout<inst_data = [32, 16], lane_layout = [1, 16], lane_data = [4, 1]>}> :
// CHECK-SAME: !xegpu.tensor_desc<32x32xf8E8M0FNU, #xegpu.layout<inst_data = [32, 16], lane_layout = [1, 16], lane_data = [4, 1]>> -> vector<32x32xf8E8M0FNU>
// CHECK: %[[T8:.*]] = xegpu.dpas_mx %[[T2]], %[[T3]], %[[CST]] scale_a = %[[T5]] scale_b = %[[T7]]
// CHECK-SAME: <{layout_a = #xegpu.layout<inst_data = [8, 32], lane_layout = [1, 16], lane_data = [1, 2]>, layout_a_scale = #xegpu.layout<inst_data = [8, 1], lane_layout = [8, 1], lane_data = [1, 1]>, layout_b = #xegpu.layout<inst_data = [32, 16], lane_layout = [1, 16], lane_data = [4, 1]>, layout_b_scale = #xegpu.layout<inst_data = [1, 16], lane_layout = [1, 16], lane_data = [1, 1]>, layout_cd = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>}> :
// CHECK-SAME: (vector<16x1024xf8E5M2>, vector<1024x32xf8E5M2>, vector<16x32xbf16>, vector<16x32xf8E8M0FNU>, vector<32x32xf8E8M0FNU>) -> vector<16x32xbf16>
// CHECK: %[[T9:.*]] = xegpu.create_nd_tdesc %[[ARG2]] : memref<16x32xbf16> -> !xegpu.tensor_desc<16x32xbf16, #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>>
// CHECK: xegpu.store_nd %[[T8]], %[[T9]][0, 0] <{layout = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>}> : vector<16x32xbf16>, !xegpu.tensor_desc<16x32xbf16, #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>>
gpu.module @test {
func.func @dpas_mx_f8e5m2(%arg0: memref<16x1024xf8E5M2>, %arg1: memref<1024x32xf8E5M2>, %arg2: memref<16x32xbf16>,
    %arg3: memref<16x32xf8E8M0FNU>, %arg4: memref<32x32xf8E8M0FNU>) {
  %c0 = arith.constant 0 : index
  %cst = arith.constant dense<0.000000e+00> : vector<16x32xbf16>
  %0 = xegpu.create_nd_tdesc %arg0 : memref<16x1024xf8E5M2> -> !xegpu.tensor_desc<16x1024xf8E5M2>
  %1 = xegpu.create_nd_tdesc %arg1 : memref<1024x32xf8E5M2> -> !xegpu.tensor_desc<1024x32xf8E5M2>
  %2 = xegpu.load_nd %0[0, 0] : !xegpu.tensor_desc<16x1024xf8E5M2> -> vector<16x1024xf8E5M2>
  %3 = xegpu.load_nd %1[0, 0] : !xegpu.tensor_desc<1024x32xf8E5M2> -> vector<1024x32xf8E5M2>
  %4 = xegpu.create_nd_tdesc %arg3 : memref<16x32xf8E8M0FNU> -> !xegpu.tensor_desc<16x32xf8E8M0FNU>
  %5 = xegpu.load_nd %4[0, 0] : !xegpu.tensor_desc<16x32xf8E8M0FNU> -> vector<16x32xf8E8M0FNU>
  %6 = xegpu.create_nd_tdesc %arg4 : memref<32x32xf8E8M0FNU> -> !xegpu.tensor_desc<32x32xf8E8M0FNU>
  %7 = xegpu.load_nd %6[0, 0] : !xegpu.tensor_desc<32x32xf8E8M0FNU> -> vector<32x32xf8E8M0FNU>
  %8 = xegpu.dpas_mx %2, %3, %cst scale_a = %5 scale_b = %7 : (vector<16x1024xf8E5M2>, vector<1024x32xf8E5M2>, vector<16x32xbf16>, vector<16x32xf8E8M0FNU>, vector<32x32xf8E8M0FNU>) -> vector<16x32xbf16>
  %9 = xegpu.create_nd_tdesc %arg2 : memref<16x32xbf16> -> !xegpu.tensor_desc<16x32xbf16>
  xegpu.store_nd %8, %9[0, 0] : vector<16x32xbf16>, !xegpu.tensor_desc<16x32xbf16>
  return
}
}

// -----
// CHECK-LABEL: func.func @dpas_mx_f4e2m1
// CHECK-SAME: %[[ARG0:[0-9a-zA-Z]+]]: memref<16x1024xf4E2M1FN>, %[[ARG1:[0-9a-zA-Z]+]]: memref<1024x32xf4E2M1FN>, %[[ARG2:[0-9a-zA-Z]+]]: memref<16x32xbf16>
// CHECK-SAME: %[[ARG3:[0-9a-zA-Z]+]]: memref<16x32xf8E8M0FNU>, %[[ARG4:[0-9a-zA-Z]+]]: memref<32x32xf8E8M0FNU>
// CHECK: %[[CST:.*]] = arith.constant {layout_result_0 = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>} dense<0.000000e+00> : vector<16x32xbf16>
// CHECK: %[[T0:.*]] = xegpu.create_nd_tdesc %[[ARG0]] : memref<16x1024xf4E2M1FN> -> !xegpu.tensor_desc<16x1024xf4E2M1FN, #xegpu.layout<inst_data = [8, 64], lane_layout = [1, 16], lane_data = [1, 4]>>
// CHECK: %[[T1:.*]] = xegpu.create_nd_tdesc %[[ARG1]] : memref<1024x32xf4E2M1FN> -> !xegpu.tensor_desc<1024x32xf4E2M1FN, #xegpu.layout<inst_data = [64, 16], lane_layout = [1, 16], lane_data = [8, 1]>>
// CHECK: %[[T2:.*]] = xegpu.load_nd %[[T0]][0, 0] <{layout = #xegpu.layout<inst_data = [8, 64], lane_layout = [1, 16], lane_data = [1, 4]>}> :
// CHECK-SAME: !xegpu.tensor_desc<16x1024xf4E2M1FN, #xegpu.layout<inst_data = [8, 64], lane_layout = [1, 16], lane_data = [1, 4]>> -> vector<16x1024xf4E2M1FN>
// CHECK: %[[T3:.*]] = xegpu.load_nd %[[T1]][0, 0] <{layout = #xegpu.layout<inst_data = [64, 16], lane_layout = [1, 16], lane_data = [8, 1]>}> :
// CHECK-SAME: !xegpu.tensor_desc<1024x32xf4E2M1FN, #xegpu.layout<inst_data = [64, 16], lane_layout = [1, 16], lane_data = [8, 1]>> -> vector<1024x32xf4E2M1FN>
// CHECK: %[[T4:.*]] = xegpu.create_nd_tdesc %[[ARG3]] : memref<16x32xf8E8M0FNU> -> !xegpu.tensor_desc<16x32xf8E8M0FNU, #xegpu.layout<inst_data = [16, 32], lane_layout = [16, 1], lane_data = [1, 4], order = [0, 1]>>
// CHECK: %[[T5:.*]] = xegpu.load_nd %[[T4]][0, 0] <{layout = #xegpu.layout<inst_data = [16, 32], lane_layout = [16, 1], lane_data = [1, 4], order = [0, 1]>}> :
// CHECK-SAME: !xegpu.tensor_desc<16x32xf8E8M0FNU, #xegpu.layout<inst_data = [16, 32], lane_layout = [16, 1], lane_data = [1, 4], order = [0, 1]>> -> vector<16x32xf8E8M0FNU>
// CHECK: %[[T6:.*]] = xegpu.create_nd_tdesc %[[ARG4]] : memref<32x32xf8E8M0FNU> -> !xegpu.tensor_desc<32x32xf8E8M0FNU, #xegpu.layout<inst_data = [32, 16], lane_layout = [1, 16], lane_data = [4, 1]>>
// CHECK: %[[T7:.*]] = xegpu.load_nd %[[T6]][0, 0] <{layout = #xegpu.layout<inst_data = [32, 16], lane_layout = [1, 16], lane_data = [4, 1]>}> :
// CHECK-SAME: !xegpu.tensor_desc<32x32xf8E8M0FNU, #xegpu.layout<inst_data = [32, 16], lane_layout = [1, 16], lane_data = [4, 1]>> -> vector<32x32xf8E8M0FNU>
// CHECK: %[[T8:.*]] = xegpu.dpas_mx %[[T2]], %[[T3]], %[[CST]] scale_a = %[[T5]] scale_b = %[[T7]]
// CHECK-SAME: <{layout_a = #xegpu.layout<inst_data = [8, 64], lane_layout = [1, 16], lane_data = [1, 4]>, layout_a_scale = #xegpu.layout<inst_data = [8, 2], lane_layout = [8, 1], lane_data = [1, 1]>, layout_b = #xegpu.layout<inst_data = [64, 16], lane_layout = [1, 16], lane_data = [8, 1]>, layout_b_scale = #xegpu.layout<inst_data = [2, 16], lane_layout = [1, 16], lane_data = [1, 1]>, layout_cd = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>}> :
// CHECK-SAME: (vector<16x1024xf4E2M1FN>, vector<1024x32xf4E2M1FN>, vector<16x32xbf16>, vector<16x32xf8E8M0FNU>, vector<32x32xf8E8M0FNU>) -> vector<16x32xbf16>
// CHECK: %[[T9:.*]] = xegpu.create_nd_tdesc %[[ARG2]] : memref<16x32xbf16> -> !xegpu.tensor_desc<16x32xbf16, #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>>
// CHECK: xegpu.store_nd %[[T8]], %[[T9]][0, 0] <{layout = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>}> : vector<16x32xbf16>, !xegpu.tensor_desc<16x32xbf16, #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>>
gpu.module @test {
func.func @dpas_mx_f4e2m1(%arg0: memref<16x1024xf4E2M1FN>, %arg1: memref<1024x32xf4E2M1FN>, %arg2: memref<16x32xbf16>,
    %arg3: memref<16x32xf8E8M0FNU>, %arg4: memref<32x32xf8E8M0FNU>) {
  %c0 = arith.constant 0 : index
  %cst = arith.constant dense<0.000000e+00> : vector<16x32xbf16>
  %0 = xegpu.create_nd_tdesc %arg0 : memref<16x1024xf4E2M1FN> -> !xegpu.tensor_desc<16x1024xf4E2M1FN>
  %1 = xegpu.create_nd_tdesc %arg1 : memref<1024x32xf4E2M1FN> -> !xegpu.tensor_desc<1024x32xf4E2M1FN>
  %2 = xegpu.load_nd %0[0, 0] : !xegpu.tensor_desc<16x1024xf4E2M1FN> -> vector<16x1024xf4E2M1FN>
  %3 = xegpu.load_nd %1[0, 0] : !xegpu.tensor_desc<1024x32xf4E2M1FN> -> vector<1024x32xf4E2M1FN>
  %4 = xegpu.create_nd_tdesc %arg3 : memref<16x32xf8E8M0FNU> -> !xegpu.tensor_desc<16x32xf8E8M0FNU>
  %5 = xegpu.load_nd %4[0, 0] : !xegpu.tensor_desc<16x32xf8E8M0FNU> -> vector<16x32xf8E8M0FNU>
  %6 = xegpu.create_nd_tdesc %arg4 : memref<32x32xf8E8M0FNU> -> !xegpu.tensor_desc<32x32xf8E8M0FNU>
  %7 = xegpu.load_nd %6[0, 0] : !xegpu.tensor_desc<32x32xf8E8M0FNU> -> vector<32x32xf8E8M0FNU>
  %8 = xegpu.dpas_mx %2, %3, %cst scale_a = %5 scale_b = %7 : (vector<16x1024xf4E2M1FN>, vector<1024x32xf4E2M1FN>, vector<16x32xbf16>, vector<16x32xf8E8M0FNU>, vector<32x32xf8E8M0FNU>) -> vector<16x32xbf16>
  %9 = xegpu.create_nd_tdesc %arg2 : memref<16x32xbf16> -> !xegpu.tensor_desc<16x32xbf16>
  xegpu.store_nd %8, %9[0, 0] : vector<16x32xbf16>, !xegpu.tensor_desc<16x32xbf16>
  return
}
}

// -----
// shape_cast collapse [8, 16, 32] -> [4096]: lane/inst factors fill the fast
// innermost dim first.
gpu.module @test {
// CHECK-LABEL: func.func @vector_shape_cast_collapse_innermost(
// CHECK: %[[CST:.*]] = arith.constant {layout_result_0 = #xegpu.layout<inst_data = [1, 1, 32], lane_layout = [1, 1, 16], lane_data = [1, 1, 1]>} dense<0.000000e+00> : vector<8x16x32xf16>
// CHECK: %[[CAST:.*]] = vector.shape_cast %[[CST]] {layout_result_0 = #xegpu.layout<inst_data = [32], lane_layout = [16], lane_data = [1]>} : vector<8x16x32xf16> to vector<4096xf16>
func.func @vector_shape_cast_collapse_innermost(%arg0: memref<4096xf16>) {
    %cst_v = arith.constant dense<0.000000e+00> : vector<8x16x32xf16>
    %0 = vector.shape_cast %cst_v : vector<8x16x32xf16> to vector<4096xf16>
    %mask = arith.constant dense<true> : vector<4096xi1>
    %offsets = vector.step : vector<4096xindex>
    xegpu.store %0, %arg0[%offsets], %mask <{layout = #xegpu.layout<inst_data = [32], lane_layout = [16], lane_data = [1]>}> : vector<4096xf16>, memref<4096xf16>, vector<4096xindex>, vector<4096xi1>
    return
  }
}

// -----
// shape_cast collapse [2, 8, 32] -> [512]: the innermost src dim absorbs the
// full lane distribution, leaving the remaining inst_data factor for dim 1.
gpu.module @test {
// CHECK-LABEL: func.func @vector_shape_cast_collapse_lane_layout_spill_inward(
// CHECK: %[[CST:.*]] = arith.constant {layout_result_0 = #xegpu.layout<inst_data = [1, 2, 32], lane_layout = [1, 1, 16], lane_data = [1, 1, 2]>} dense<0.000000e+00> : vector<2x8x32xf16>
// CHECK: %[[CAST:.*]] = vector.shape_cast %[[CST]] {layout_result_0 = #xegpu.layout<inst_data = [64], lane_layout = [16], lane_data = [2]>} : vector<2x8x32xf16> to vector<512xf16>
func.func @vector_shape_cast_collapse_lane_layout_spill_inward(%arg0: memref<512xf16>) {
    %cst_v = arith.constant dense<0.000000e+00> : vector<2x8x32xf16>
    %0 = vector.shape_cast %cst_v : vector<2x8x32xf16> to vector<512xf16>
    %mask = arith.constant dense<true> : vector<512xi1>
    %offsets = vector.step : vector<512xindex>
    xegpu.store %0, %arg0[%offsets], %mask <{layout = #xegpu.layout<inst_data = [64], lane_layout = [16], lane_data = [2]>}> : vector<512xf16>, memref<512xf16>, vector<512xindex>, vector<512xi1>
    return
  }
}

// -----
// shape_cast collapse [2, 4, 8, 16] -> [8, 128]: multiple non-trivial groups,
// exercising the general matchDimCollapse path.
gpu.module @test {
// CHECK-LABEL: func.func @vector_shape_cast_collapse_multi_groups(
// CHECK: %[[CST:.*]] = arith.constant {layout_result_0 = #xegpu.layout<inst_data = [1, 1, 1, 16], lane_layout = [1, 1, 1, 16], lane_data = [1, 1, 1, 1]>} dense<0.000000e+00> : vector<2x4x8x16xf16>
// CHECK: %[[CAST:.*]] = vector.shape_cast %[[CST]] {layout_result_0 = #xegpu.layout<inst_data = [1, 16], lane_layout = [1, 16], lane_data = [1, 1]>} : vector<2x4x8x16xf16> to vector<8x128xf16>
func.func @vector_shape_cast_collapse_multi_groups(%arg0: memref<8x128xf16>) {
    %cst_v = arith.constant dense<0.000000e+00> : vector<2x4x8x16xf16>
    %0 = vector.shape_cast %cst_v : vector<2x4x8x16xf16> to vector<8x128xf16>
    %tdesc = xegpu.create_nd_tdesc %arg0 : memref<8x128xf16> -> !xegpu.tensor_desc<8x128xf16>
    xegpu.store_nd %0, %tdesc[0, 0] <{layout = #xegpu.layout<inst_data = [1, 16], lane_layout = [1, 16], lane_data = [1, 1]>}> : vector<8x128xf16>, !xegpu.tensor_desc<8x128xf16>
    return
  }
}

// -----
// broadcast feeding a shape_cast collapse [8, 32, 32] -> [256, 32]: lanes and
// lane_data of the collapsed dim wrap around onto the fast innermost dim.
gpu.module @test {
// CHECK-LABEL: gpu.func @shape_cast_collapse_lane_layout(
// CHECK: %[[CST:.*]] = arith.constant {layout_result_0 = #xegpu.layout<inst_data = [1, 1, 4], lane_layout = [1, 8, 4], lane_data = [1, 1, 1], order = [1, 0, 2]>} {{.*}} : vector<8x1x32xf8E8M0FNU>
// CHECK: %[[BC:.*]] = vector.broadcast %[[CST]] {layout_result_0 = #xegpu.layout<inst_data = [1, 16, 4], lane_layout = [1, 8, 4], lane_data = [1, 2, 1], order = [1, 0, 2]>} : vector<8x1x32xf8E8M0FNU> to vector<8x32x32xf8E8M0FNU>
// CHECK: %[[CAST:.*]] = vector.shape_cast %[[BC]] {layout_result_0 = #xegpu.layout<inst_data = [16, 4], lane_layout = [8, 4], lane_data = [2, 1], order = [0, 1]>} : vector<8x32x32xf8E8M0FNU> to vector<256x32xf8E8M0FNU>
  gpu.func @shape_cast_collapse_lane_layout(%dst: memref<256x32xf8E8M0FNU>) kernel {
    %cst = arith.constant dense<0.000000e+00> : vector<8x1x32xf8E8M0FNU>
    %bc = vector.broadcast %cst : vector<8x1x32xf8E8M0FNU> to vector<8x32x32xf8E8M0FNU>
    %sc = vector.shape_cast %bc : vector<8x32x32xf8E8M0FNU> to vector<256x32xf8E8M0FNU>
    %tdesc = xegpu.create_nd_tdesc %dst : memref<256x32xf8E8M0FNU> -> !xegpu.tensor_desc<256x32xf8E8M0FNU>
    xegpu.store_nd %sc, %tdesc[0, 0] <{layout = #xegpu.layout<inst_data = [16, 4], lane_layout = [8, 4], lane_data = [2, 1], order = [0, 1]>}> : vector<256x32xf8E8M0FNU>, !xegpu.tensor_desc<256x32xf8E8M0FNU>
    gpu.return
  }
}

// -----
// completeBlockStoreLaneLayoutFromInstData: user supplies only inst_data on a
// store_nd; lane_layout / lane_data are completed from it (data sink, no
// consumer). inst_data=[8,16] -> lane_layout=[1,16], lane_data=[1,1].
gpu.module @test {
// CHECK-LABEL: func.func @complete_store_nd_inst_data(
// CHECK: xegpu.store_nd %{{.*}} <{layout = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>}> : vector<8x32xf32>, !xegpu.tensor_desc<8x32xf32, #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>>
func.func @complete_store_nd_inst_data(%arg0: memref<8x32xf32>) {
  %cst = arith.constant dense<0.000000e+00> : vector<8x32xf32>
  %0 = xegpu.create_nd_tdesc %arg0 : memref<8x32xf32> -> !xegpu.tensor_desc<8x32xf32>
  xegpu.store_nd %cst, %0[0, 0] <{layout = #xegpu.layout<inst_data = [8, 16]>}> : vector<8x32xf32>, !xegpu.tensor_desc<8x32xf32>
  return
}
}

// -----
// completeBlockStoreLaneLayoutFromInstData (prefetch path): prefetch_nd is also
// a data sink served by the same helper. inst_data=[8,16] -> [1,16]/[1,1].
gpu.module @test {
// CHECK-LABEL: func.func @complete_prefetch_nd_inst_data(
// CHECK: xegpu.prefetch_nd %{{.*}} <{{{.*}}layout = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>}> : !xegpu.tensor_desc<8x32xf32, #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>>
func.func @complete_prefetch_nd_inst_data(%arg0: memref<8x32xf32>) {
  %0 = xegpu.create_nd_tdesc %arg0 : memref<8x32xf32> -> !xegpu.tensor_desc<8x32xf32>
  xegpu.prefetch_nd %0[0, 0] <{l1_hint = #xegpu.cache_hint<cached>, layout = #xegpu.layout<inst_data = [8, 16]>}> : !xegpu.tensor_desc<8x32xf32>
  return
}
}

// -----
// completeBlockLoadLaneLayoutFromInstData: load_nd feeds a DPAS, so the consumer
// supplies the transform / transpose / packing properties while lane_layout /
// lane_data are recomputed from inst_data. A (inst=[8,16]) -> [1,16]/[1,1];
// B (inst=[16,16], VNNI packing from the DPAS B consumer) -> [1,16]/[2,1].
gpu.module @test {
// CHECK-LABEL: func.func @complete_load_nd_inst_data(
// CHECK: xegpu.load_nd %{{.*}} <{layout = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>}> : !xegpu.tensor_desc<8x16xf16, #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>> -> vector<8x16xf16>
// CHECK: xegpu.load_nd %{{.*}} <{layout = #xegpu.layout<inst_data = [16, 16], lane_layout = [1, 16], lane_data = [2, 1]>}> : !xegpu.tensor_desc<16x16xf16, #xegpu.layout<inst_data = [16, 16], lane_layout = [1, 16], lane_data = [2, 1]>> -> vector<16x16xf16>
func.func @complete_load_nd_inst_data(%arg0: memref<8x16xf16>, %arg1: memref<16x16xf16>, %arg2: memref<8x16xf32>) {
  %cst = arith.constant dense<0.000000e+00> : vector<8x16xf32>
  %0 = xegpu.create_nd_tdesc %arg0 : memref<8x16xf16> -> !xegpu.tensor_desc<8x16xf16>
  %1 = xegpu.create_nd_tdesc %arg1 : memref<16x16xf16> -> !xegpu.tensor_desc<16x16xf16>
  %2 = xegpu.load_nd %0[0, 0] <{layout = #xegpu.layout<inst_data = [8, 16]>}> : !xegpu.tensor_desc<8x16xf16> -> vector<8x16xf16>
  %3 = xegpu.load_nd %1[0, 0] <{layout = #xegpu.layout<inst_data = [16, 16]>}> : !xegpu.tensor_desc<16x16xf16> -> vector<16x16xf16>
  %4 = xegpu.dpas %2, %3, %cst : vector<8x16xf16>, vector<16x16xf16>, vector<8x16xf32> -> vector<8x16xf32>
  %5 = xegpu.create_nd_tdesc %arg2 : memref<8x16xf32> -> !xegpu.tensor_desc<8x16xf32>
  xegpu.store_nd %4, %5[0, 0]  : vector<8x16xf32>, !xegpu.tensor_desc<8x16xf32>
  return
}
}

// -----
// The store gives only the instruction shape, inst_data = [1, 16].
// Its offsets are all equal, allowing only one element per lane.
// Completion gives lane_layout = [1, 16] and lane_data = [1, 1].
// These sixteen lanes cover the requested instruction shape exactly.
gpu.module @test {
// CHECK-LABEL: func.func @complete_scatter_store_inst_data(
// CHECK: xegpu.store %{{.*}} <{layout = #xegpu.layout<inst_data = [1, 16], lane_layout = [1, 16], lane_data = [1, 1]>}> : vector<16x32xf32>, memref<512xf32>, vector<16x32xindex>, vector<16x32xi1>
func.func @complete_scatter_store_inst_data(%src: memref<512xf32>) {
  %mask = arith.constant dense<1> : vector<16x32xi1>
  %offset = arith.constant dense<12> : vector<16x32xindex>
  %data = arith.constant dense<0.000000e+00> : vector<16x32xf32>
  xegpu.store %data, %src[%offset], %mask <{layout = #xegpu.layout<inst_data = [1, 16]>}>
      : vector<16x32xf32>, memref<512xf32>, vector<16x32xindex>, vector<16x32xi1>
  return
}
}

// -----
// Complete the gather's instruction shape, inst_data = [1, 16], from its
// consumer. Its consumer is the store, whose layout was completed first.
// Reusing that layout gives one element per lane across sixteen lanes.
// This covers the requested instruction shape exactly.
gpu.module @test {
// CHECK-LABEL: func.func @complete_scatter_load_inst_data(
// CHECK: xegpu.load %{{.*}} <{layout = #xegpu.layout<inst_data = [1, 16], lane_layout = [1, 16], lane_data = [1, 1]>}> : memref<512xf32>, vector<16x32xindex>, vector<16x32xi1> -> vector<16x32xf32>
func.func @complete_scatter_load_inst_data(%src: memref<512xf32>) {
  %mask = arith.constant dense<1> : vector<16x32xi1>
  %offset = arith.constant dense<12> : vector<16x32xindex>
  %0 = xegpu.load %src[%offset], %mask <{layout = #xegpu.layout<inst_data = [1, 16]>}>
      : memref<512xf32>, vector<16x32xindex>, vector<16x32xi1> -> vector<16x32xf32>
  xegpu.store %0, %src[%offset], %mask <{layout = #xegpu.layout<inst_data = [1, 16]>}>
      : vector<16x32xf32>, memref<512xf32>, vector<16x32xindex>, vector<16x32xi1>
  return
}
}

// -----
// completeDpasLaneLayoutFromInstData: user supplies only inst_data on all three
// DPAS operands; lane info is completed from each operand's shape / matmul role.
// A=[8,16]->[1,16]/[1,1]; B=[16,16]->[1,16]/[2,1] (VNNI); CD=[8,16]->[1,16]/[1,1].
gpu.module @test {
// CHECK-LABEL: func.func @complete_dpas_inst_data(
// CHECK: xegpu.dpas %{{.*}}, %{{.*}}, %{{.*}} <{layout_a = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>, layout_b = #xegpu.layout<inst_data = [16, 16], lane_layout = [1, 16], lane_data = [2, 1]>, layout_cd = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>}> : vector<8x16xf16>, vector<16x16xf16>, vector<8x16xf32> -> vector<8x16xf32>
func.func @complete_dpas_inst_data(%arg0: vector<8x16xf16>, %arg1: vector<16x16xf16>) {
  %cst = arith.constant dense<0.000000e+00> : vector<8x16xf32>
  %0 = xegpu.dpas %arg0, %arg1, %cst <{
      layout_a = #xegpu.layout<inst_data = [8, 16]>,
      layout_b = #xegpu.layout<inst_data = [16, 16]>,
      layout_cd = #xegpu.layout<inst_data = [8, 16]>}>
      : vector<8x16xf16>, vector<16x16xf16>, vector<8x16xf32> -> vector<8x16xf32>
  return
}
}

// -----
// completeDpasMxLaneLayoutFromInstData: user supplies only inst_data on A/B/C-D;
// lane info completed from shapes and scale layouts re-derived via
// createScaleLayout. Matches the dpas_mx_f8e5m2 default-path result.
gpu.module @test {
// CHECK-LABEL: func.func @complete_dpas_mx_inst_data(
// CHECK: xegpu.dpas_mx %{{.*}}, %{{.*}}, %{{.*}} scale_a = %{{[0-9a-zA-Z]+}} scale_b = %{{[0-9a-zA-Z]+}}
// CHECK-SAME: <{layout_a = #xegpu.layout<inst_data = [8, 32], lane_layout = [1, 16], lane_data = [1, 2]>, layout_a_scale = #xegpu.layout<inst_data = [8, 1], lane_layout = [8, 1], lane_data = [1, 1]>, layout_b = #xegpu.layout<inst_data = [32, 16], lane_layout = [1, 16], lane_data = [4, 1]>, layout_b_scale = #xegpu.layout<inst_data = [1, 16], lane_layout = [1, 16], lane_data = [1, 1]>, layout_cd = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>}> :
func.func @complete_dpas_mx_inst_data(%arg0: vector<16x1024xf8E5M2>, %arg1: vector<1024x32xf8E5M2>,
    %arg2: vector<16x32xf8E8M0FNU>, %arg3: vector<32x32xf8E8M0FNU>) {
  %cst = arith.constant dense<0.000000e+00> : vector<16x32xbf16>
  %0 = xegpu.dpas_mx %arg0, %arg1, %cst scale_a = %arg2 scale_b = %arg3 <{
      layout_a = #xegpu.layout<inst_data = [8, 32]>,
      layout_a_scale = #xegpu.layout<inst_data = [8, 1]>,
      layout_b = #xegpu.layout<inst_data = [32, 16]>,
      layout_b_scale = #xegpu.layout<inst_data = [1, 16]>,
      layout_cd = #xegpu.layout<inst_data = [8, 16]>}>
      : (vector<16x1024xf8E5M2>, vector<1024x32xf8E5M2>, vector<16x32xbf16>, vector<16x32xf8E8M0FNU>, vector<32x32xf8E8M0FNU>) -> vector<16x32xbf16>
  return
}
}

// -----
// %trunc has two consumers: the broadcast/transpose chain (nearer in program
// order, back-propagates a slice layout) and the store_nd of %trunc (farther,
// back-propagates a plain layout). `meet` must keep the nearer consumer's
// layout, preserving its inst_data / lane_layout / lane_data fields.
gpu.module @test {
  // CHECK-LABEL: truncf_prefers_nearer_user
  // CHECK: %[[TRUNC:.*]] = arith.truncf
  // CHECK-SAME: {layout_result_0 = #xegpu.slice<#xegpu.layout<inst_data = [16, 8, 1], lane_layout = [16, 1, 1], lane_data = [1, 1, 1], order = [0, 2, 1]>, dims = [0]>}
  // CHECK-SAME: : vector<32x4xbf16> to vector<32x4xf8E8M0FNU>
  gpu.func @truncf_prefers_nearer_user(%src: memref<32x128xbf16>, %dst_red: memref<32x128xf8E8M0FNU>,
      %dst_plain: memref<32x4xf8E8M0FNU>) kernel {
    %cst = arith.constant dense<0xFF80> : vector<32x4xbf16>
    %tdesc = xegpu.create_nd_tdesc %src : memref<32x128xbf16> -> !xegpu.tensor_desc<32x128xbf16>
    %load = xegpu.load_nd %tdesc[0, 0] : !xegpu.tensor_desc<32x128xbf16> -> vector<32x128xbf16>
    %sc1 = vector.shape_cast %load : vector<32x128xbf16> to vector<32x4x32xbf16>
    %red = vector.multi_reduction <maximumf>, %sc1, %cst [2] : vector<32x4x32xbf16> to vector<32x4xbf16>
    %trunc = arith.truncf %red : vector<32x4xbf16> to vector<32x4xf8E8M0FNU>
    %bcast = vector.broadcast %trunc : vector<32x4xf8E8M0FNU> to vector<32x32x4xf8E8M0FNU>
    %bcast2 = vector.transpose %bcast, [1, 2, 0] : vector<32x32x4xf8E8M0FNU> to vector<32x4x32xf8E8M0FNU>
    %sc2 = vector.shape_cast %bcast2 : vector<32x4x32xf8E8M0FNU> to vector<32x128xf8E8M0FNU>
    %tdesc_red = xegpu.create_nd_tdesc %dst_red : memref<32x128xf8E8M0FNU> -> !xegpu.tensor_desc<32x128xf8E8M0FNU>
    xegpu.store_nd %sc2, %tdesc_red[0, 0] <{layout = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>}> : vector<32x128xf8E8M0FNU>, !xegpu.tensor_desc<32x128xf8E8M0FNU>
    %tdesc_plain = xegpu.create_nd_tdesc %dst_plain : memref<32x4xf8E8M0FNU> -> !xegpu.tensor_desc<32x4xf8E8M0FNU>
    xegpu.store_nd %trunc, %tdesc_plain[0, 0] <{layout = #xegpu.layout<inst_data = [8, 2], lane_layout = [8, 1], lane_data = [1, 1]>}> : vector<32x4xf8E8M0FNU>, !xegpu.tensor_desc<32x4xf8E8M0FNU>
    gpu.return
  }
}

// -----
gpu.module @test {
// CHECK-LABEL: func.func @shape_cast_split_fills_strided_inner_dim(
// CHECK: %[[CAST:.*]] = vector.shape_cast %{{.*}} {layout_result_0 = #xegpu.layout<inst_data = [1, 2, 32], lane_layout = [1, 2, 8], lane_data = [1, 1, 4]>} : vector<16x1024xbf16> to vector<16x32x32xbf16>
func.func @shape_cast_split_fills_strided_inner_dim(%arg0: memref<16x1024xbf16>) {
  %0 = xegpu.create_nd_tdesc %arg0 : memref<16x1024xbf16> -> !xegpu.tensor_desc<16x1024xbf16>
  %1 = xegpu.load_nd %0[0, 0] : !xegpu.tensor_desc<16x1024xbf16> -> vector<16x1024xbf16>
  %2 = vector.shape_cast %1 : vector<16x1024xbf16> to vector<16x32x32xbf16>
  %3 = xegpu.convert_layout %2
     <{target_layout = #xegpu.layout<inst_data = [1, 2, 8], lane_layout = [1, 2, 8], lane_data = [1, 1, 1]>}>
     : vector<16x32x32xbf16>
  return
}
}

// -----
// A group of three dims: the lanes cover dim 1 and dim 2 exactly once (2 and 8
// lanes) and are not distributed over dim 3, so the fill hands dim 3 to each
// lane whole - lane_data = [1, 1, 1, 16], one contiguous run of 16 per lane,
// which collapses to inst_data = [1, 256], lane_layout = [1, 16],
// lane_data = [1, 16] on the 16x256 source. Dim 2 is already covered exactly
// once, so the fill leaves it as it is.
gpu.module @test {
// CHECK-LABEL: func.func @shape_cast_split_fills_undistributed_inner_dim(
// CHECK: %[[CAST:.*]] = vector.shape_cast %{{.*}} {layout_result_0 = #xegpu.layout<inst_data = [1, 2, 8, 16], lane_layout = [1, 2, 8, 1], lane_data = [1, 1, 1, 16]>} : vector<16x256xbf16> to vector<16x2x8x16xbf16>
func.func @shape_cast_split_fills_undistributed_inner_dim(%arg0: memref<16x256xbf16>) {
  %0 = xegpu.create_nd_tdesc %arg0 : memref<16x256xbf16> -> !xegpu.tensor_desc<16x256xbf16>
  %1 = xegpu.load_nd %0[0, 0] : !xegpu.tensor_desc<16x256xbf16> -> vector<16x256xbf16>
  %2 = vector.shape_cast %1 : vector<16x256xbf16> to vector<16x2x8x16xbf16>
  %3 = xegpu.convert_layout %2
     <{target_layout = #xegpu.layout<inst_data = [1, 2, 8, 1], lane_layout = [1, 2, 8, 1], lane_data = [1, 1, 1, 1]>}>
     : vector<16x2x8x16xbf16>
  return
}
}

// -----
// A 32-bit block load cannot pack along the innermost dim, so the load_nd
// anchor insists on unit lane_data even though its multi_reduction consumer
// asks to pack 16 elements per lane into lane_data.
gpu.module @test {
// CHECK-LABEL: func.func @f32_reduction_from_load_nd(
// CHECK: %[[TD:.*]] = xegpu.create_nd_tdesc %{{.*}} : memref<16x16xf32> -> !xegpu.tensor_desc<16x16xf32, #xegpu.layout<inst_data = [16, 8], lane_layout = [16, 1], lane_data = [1, 1], order = [0, 1]>>
// CHECK: %[[LOAD:.*]] = xegpu.load_nd %[[TD]][0, 0] <{layout = #xegpu.layout<inst_data = [16, 8], lane_layout = [16, 1], lane_data = [1, 1], order = [0, 1]>}>
// CHECK: %{{.*}} = vector.multi_reduction <add>, %[[LOAD]], %{{.*}} {layout_result_0 = #xegpu.slice<#xegpu.layout<inst_data = [16, 16], lane_layout = [16, 1], lane_data = [1, 16]>, dims = [1]>} [1] : vector<16x16xf32> to vector<16xf32>
func.func @f32_reduction_from_load_nd(%arg0: memref<16x16xf32>, %arg1: memref<256xf32>) {
  %cst = arith.constant dense<0.000000e+00> : vector<16xf32>
  %mask = arith.constant dense<true> : vector<16xi1>
  %offset = vector.step : vector<16xindex>
  %t = xegpu.create_nd_tdesc %arg0 : memref<16x16xf32> -> !xegpu.tensor_desc<16x16xf32>
  %v = xegpu.load_nd %t[0, 0] : !xegpu.tensor_desc<16x16xf32> -> vector<16x16xf32>
  %0 = vector.multi_reduction <add>, %v, %cst [1] : vector<16x16xf32> to vector<16xf32>
  xegpu.store %0, %arg1[%offset], %mask : vector<16xf32>, memref<256xf32>, vector<16xindex>, vector<16xi1>
  return
}
}

// -----
// The consumer slices exactly the reduction dim, so its parent is reused and
// lends its blocking on dim 0: inst_data = [8, 16], not the [1, 16] lane
// footprint.
gpu.module @test {
// CHECK-LABEL: func.func @reduction_keeps_consumer_blocking(
// CHECK: %[[LOAD:.*]] = xegpu.load_nd %{{.*}}[0, 0] <{layout = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>}>
// CHECK: %[[RED:.*]] = vector.multi_reduction <add>, %[[LOAD]], %{{.*}} {layout_result_0 = #xegpu.slice<#xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>, dims = [1]>} [1] : vector<16x64xf32> to vector<16xf32>
// CHECK: %[[CAST:.*]] = vector.shape_cast %[[RED]] {layout_result_0 = #xegpu.layout<inst_data = [8, 1], lane_layout = [1, 16], lane_data = [1, 1]>} : vector<16xf32> to vector<16x1xf32>
// CHECK: %[[BCAST:.*]] = vector.broadcast %[[CAST]] {layout_result_0 = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>} : vector<16x1xf32> to vector<16x64xf32>
// CHECK: arith.divf %[[LOAD]], %[[BCAST]] {layout_result_0 = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>} : vector<16x64xf32>
func.func @reduction_keeps_consumer_blocking(%arg0: memref<16x64xf32>, %arg1: memref<16x64xf32>) {
  %cst = arith.constant dense<0.000000e+00> : vector<16xf32>
  %t = xegpu.create_nd_tdesc %arg0 : memref<16x64xf32> -> !xegpu.tensor_desc<16x64xf32>
  %v = xegpu.load_nd %t[0, 0] : !xegpu.tensor_desc<16x64xf32> -> vector<16x64xf32>
  %0 = vector.multi_reduction <add>, %v, %cst [1] : vector<16x64xf32> to vector<16xf32>
  %1 = vector.shape_cast %0 : vector<16xf32> to vector<16x1xf32>
  %2 = vector.broadcast %1 : vector<16x1xf32> to vector<16x64xf32>
  %3 = arith.divf %v, %2 : vector<16x64xf32>
  %o = xegpu.create_nd_tdesc %arg1 : memref<16x64xf32> -> !xegpu.tensor_desc<16x64xf32>
  xegpu.store_nd %3, %o[0, 0] : vector<16x64xf32>, !xegpu.tensor_desc<16x64xf32>
  return
}
}

// -----
// Same reuse, but the reduction dim holds only 4 elements while the parent
// spreads all 16 lanes along it -- it sized that dim against the unit dim the
// consumer sliced away, not against the source. The reused lane_layout is
// capped to what the dim has to give, [1, 4], so the source stays
// distributable; dim 0 still takes the parent's blocking of 8.
// Use a constant source so its propagated layout is visible in the output.
gpu.module @test {
// CHECK-LABEL: func.func @reduction_narrow_dim_clamps_parent_lanes(
// CHECK: %[[SRC:.*]] = arith.constant {layout_result_0 = #xegpu.layout<inst_data = [8, 4], lane_layout = [1, 4], lane_data = [1, 1]>} dense<1.000000e+00> : vector<16x4xf32>
// CHECK: %[[RED:.*]] = vector.multi_reduction <add>, %[[SRC]], %{{.*}} {layout_result_0 = #xegpu.slice<#xegpu.layout<inst_data = [8, 4], lane_layout = [1, 4], lane_data = [1, 1]>, dims = [1]>} [1] : vector<16x4xf32> to vector<16xf32>
// CHECK: %[[CAST:.*]] = vector.shape_cast %[[RED]] {layout_result_0 = #xegpu.layout<inst_data = [8, 1], lane_layout = [1, 16], lane_data = [1, 1]>} : vector<16xf32> to vector<16x1xf32>
// CHECK: vector.broadcast %[[CAST]] {layout_result_0 = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>} : vector<16x1xf32> to vector<16x64xf32>
func.func @reduction_narrow_dim_clamps_parent_lanes(%arg0: memref<16x64xf32>) {
  %src = arith.constant dense<1.000000e+00> : vector<16x4xf32>
  %cst = arith.constant dense<0.000000e+00> : vector<16xf32>
  %0 = vector.multi_reduction <add>, %src, %cst [1] : vector<16x4xf32> to vector<16xf32>
  %1 = vector.shape_cast %0 : vector<16xf32> to vector<16x1xf32>
  %2 = vector.broadcast %1 : vector<16x1xf32> to vector<16x64xf32>
  %o = xegpu.create_nd_tdesc %arg0 : memref<16x64xf32> -> !xegpu.tensor_desc<16x64xf32>
  xegpu.store_nd %2, %o[0, 0] : vector<16x64xf32>, !xegpu.tensor_desc<16x64xf32>
  return
}
}

// -----
// A reused parent is only capped to the source extent: the 16 parent lanes on
// dim 1 are capped to its 8 elements, giving lane_layout = [1, 8].
gpu.module @test {
// CHECK-LABEL: func.func @reduction_reused_parent_capped_lanes(
// CHECK: %[[SRC:.*]] = arith.constant {layout_result_0 = #xegpu.layout<inst_data = [8, 8], lane_layout = [1, 8], lane_data = [1, 1]>} dense<1.000000e+00> : vector<16x8xf32>
// CHECK: vector.multi_reduction <add>, %[[SRC]], %{{.*}} {layout_result_0 = #xegpu.slice<#xegpu.layout<inst_data = [8, 8], lane_layout = [1, 8], lane_data = [1, 1]>, dims = [1]>} [1] : vector<16x8xf32> to vector<16xf32>
func.func @reduction_reused_parent_capped_lanes(%arg0: memref<16x64xf32>) {
  %src = arith.constant dense<1.000000e+00> : vector<16x8xf32>
  %cst = arith.constant dense<0.000000e+00> : vector<16xf32>
  %0 = vector.multi_reduction <add>, %src, %cst [1] : vector<16x8xf32> to vector<16xf32>
  %1 = vector.shape_cast %0 : vector<16xf32> to vector<16x1xf32>
  %2 = vector.broadcast %1 : vector<16x1xf32> to vector<16x64xf32>
  %o = xegpu.create_nd_tdesc %arg0 : memref<16x64xf32> -> !xegpu.tensor_desc<16x64xf32>
  xegpu.store_nd %2, %o[0, 0] : vector<16x64xf32>, !xegpu.tensor_desc<16x64xf32>
  return
}
}

// -----
// The reused parent packs lane_data = 2 on dim 1, so its 16 lanes there are
// capped to 4 / 2 = 2.
gpu.module @test {
// CHECK-LABEL: func.func @reduction_reused_parent_capped_by_lane_data(
// CHECK: %[[SRC:.*]] = arith.constant {layout_result_0 = #xegpu.layout<inst_data = [8, 4], lane_layout = [1, 2], lane_data = [1, 2]>} dense<1.000000e+00> : vector<16x4xf16>
// CHECK: vector.multi_reduction <add>, %[[SRC]], %{{.*}} {layout_result_0 = #xegpu.slice<#xegpu.layout<inst_data = [8, 4], lane_layout = [1, 2], lane_data = [1, 2]>, dims = [1]>} [1] : vector<16x4xf16> to vector<16xf16>
func.func @reduction_reused_parent_capped_by_lane_data(%arg0: memref<16xf16>) {
  %src = arith.constant dense<1.000000e+00> : vector<16x4xf16>
  %cst = arith.constant dense<0.000000e+00> : vector<16xf16>
  %0 = vector.multi_reduction <add>, %src, %cst [1] : vector<16x4xf16> to vector<16xf16>
  %1 = xegpu.convert_layout %0 <{input_layout = #xegpu.slice<#xegpu.layout<inst_data = [8, 32], lane_layout = [1, 16], lane_data = [1, 2]>, dims = [1]>, target_layout = #xegpu.slice<#xegpu.layout<inst_data = [8, 32], lane_layout = [1, 16], lane_data = [1, 2]>, dims = [1]>}> : vector<16xf16>
  %c0 = arith.constant 0 : index
  vector.store %1, %arg0[%c0] : memref<16xf16>, vector<16xf16>
  return
}
}

// -----
// Lanes freed by capping a reused parent are not redistributed: dim 0 of the
// parent's [4, 1, 4] is capped to 2, giving [2, 1, 4].
gpu.module @test {
// CHECK-LABEL: func.func @reduction_reused_parent_no_spare_lanes(
// CHECK: %[[SRC:.*]] = arith.constant {layout_result_0 = #xegpu.layout<inst_data = [2, 1, 4], lane_layout = [2, 1, 4], lane_data = [1, 1, 1]>} dense<1.000000e+00> : vector<2x16x64xf32>
// CHECK: vector.multi_reduction <add>, %[[SRC]], %{{.*}} {layout_result_0 = #xegpu.slice<#xegpu.layout<inst_data = [2, 1, 4], lane_layout = [2, 1, 4], lane_data = [1, 1, 1]>, dims = [0, 2]>} [0, 2] : vector<2x16x64xf32> to vector<16xf32>
func.func @reduction_reused_parent_no_spare_lanes(%arg0: memref<16xf32>) {
  %src = arith.constant dense<1.000000e+00> : vector<2x16x64xf32>
  %cst = arith.constant dense<0.000000e+00> : vector<16xf32>
  %0 = vector.multi_reduction <add>, %src, %cst [0, 2] : vector<2x16x64xf32> to vector<16xf32>
  %1 = xegpu.convert_layout %0 <{input_layout = #xegpu.slice<#xegpu.layout<inst_data = [4, 1, 4], lane_layout = [4, 1, 4], lane_data = [1, 1, 1]>, dims = [0, 2]>, target_layout = #xegpu.slice<#xegpu.layout<inst_data = [4, 1, 4], lane_layout = [4, 1, 4], lane_data = [1, 1, 1]>, dims = [0, 2]>}> : vector<16xf32>
  %c0 = arith.constant 0 : index
  vector.store %1, %arg0[%c0] : memref<16xf32>, vector<16xf32>
  return
}
}

// -----
// Slice dims are a set: a consumer slicing dims = [2, 0] matches reduction dims
// [0, 2], so its parent is reused as is, not with dims 0 and 2 swapped.
gpu.module @test {
// CHECK-LABEL: func.func @reduction_reuses_parent_unsorted_slice_dims(
// CHECK: %[[SRC:.*]] = arith.constant {layout_result_0 = #xegpu.layout<inst_data = [2, 1, 8], lane_layout = [2, 1, 8], lane_data = [1, 1, 1]>} dense<1.000000e+00> : vector<4x16x64xf32>
func.func @reduction_reuses_parent_unsorted_slice_dims(%arg0: memref<16xf32>) {
  %src = arith.constant dense<1.000000e+00> : vector<4x16x64xf32>
  %cst = arith.constant dense<0.000000e+00> : vector<16xf32>
  %0 = vector.multi_reduction <add>, %src, %cst [0, 2] : vector<4x16x64xf32> to vector<16xf32>
  %1 = xegpu.convert_layout %0 <{input_layout = #xegpu.slice<#xegpu.layout<inst_data = [2, 1, 8], lane_layout = [2, 1, 8], lane_data = [1, 1, 1]>, dims = [2, 0]>, target_layout = #xegpu.slice<#xegpu.layout<inst_data = [2, 1, 8], lane_layout = [2, 1, 8], lane_data = [1, 1, 1]>, dims = [2, 0]>}> : vector<16xf32>
  %c0 = arith.constant 0 : index
  vector.store %1, %arg0[%c0] : memref<16xf32>, vector<16xf32>
  return
}
}

// -----
// A non-slice consumer that broadcasts along a unit dim places 16 lanes on it.
// The copied lanes are capped to that dim's extent of 1, and the freed lanes
// go to the reduced innermost dim.
gpu.module @test {
// CHECK-LABEL: func.func @reduction_unit_dim_caps_consumer_lanes(
// CHECK: %[[SRC:.*]] = arith.constant {layout_result_0 = #xegpu.layout<inst_data = [1, 1, 16], lane_layout = [1, 1, 16], lane_data = [1, 1, 1]>} dense<1.000000e+00> : vector<16x1x32xf32>
// CHECK: vector.multi_reduction <add>, %[[SRC]], %{{.*}} {layout_result_0 = #xegpu.slice<#xegpu.layout<inst_data = [1, 1, 16], lane_layout = [1, 1, 16], lane_data = [1, 1, 1]>, dims = [2]>} [2] : vector<16x1x32xf32> to vector<16x1xf32>
func.func @reduction_unit_dim_caps_consumer_lanes(%arg0: memref<16x64xf32>) {
  %src = arith.constant dense<1.000000e+00> : vector<16x1x32xf32>
  %cst = arith.constant dense<0.000000e+00> : vector<16x1xf32>
  %0 = vector.multi_reduction <add>, %src, %cst [2] : vector<16x1x32xf32> to vector<16x1xf32>
  %1 = vector.broadcast %0 : vector<16x1xf32> to vector<16x64xf32>
  %o = xegpu.create_nd_tdesc %arg0 : memref<16x64xf32> -> !xegpu.tensor_desc<16x64xf32>
  xegpu.store_nd %1, %o[0, 0] : vector<16x64xf32>, !xegpu.tensor_desc<16x64xf32>
  return
}
}

// -----
gpu.module @test {
// CHECK-LABEL: func.func @shape_cast_split_fills_strided_inner_dim(
// CHECK: %[[CAST:.*]] = vector.shape_cast %{{.*}} {layout_result_0 = #xegpu.layout<inst_data = [1, 2, 32], lane_layout = [1, 2, 8], lane_data = [1, 1, 4]>} : vector<16x1024xbf16> to vector<16x32x32xbf16>
func.func @shape_cast_split_fills_strided_inner_dim(%arg0: memref<16x1024xbf16>) {
  %0 = xegpu.create_nd_tdesc %arg0 : memref<16x1024xbf16> -> !xegpu.tensor_desc<16x1024xbf16>
  %1 = xegpu.load_nd %0[0, 0] : !xegpu.tensor_desc<16x1024xbf16> -> vector<16x1024xbf16>
  %2 = vector.shape_cast %1 : vector<16x1024xbf16> to vector<16x32x32xbf16>
  %3 = xegpu.convert_layout %2
     <{target_layout = #xegpu.layout<inst_data = [1, 2, 8], lane_layout = [1, 2, 8], lane_data = [1, 1, 1]>}>
     : vector<16x32x32xbf16>
  return
}
}

// -----
gpu.module @test {
// CHECK-LABEL: func.func @shape_cast_insert_unit_dim_replicated_lanes(
// CHECK: %[[CST:.*]] = arith.constant {layout_result_0 = #xegpu.slice<#xegpu.layout<inst_data = [1, 1, 4], lane_layout = [1, 4, 4], lane_data = [1, 1, 1]>, dims = [1]>} dense<0.000000e+00> : vector<8x32xf16>
// CHECK: %[[CAST:.*]] = vector.shape_cast %[[CST]] {layout_result_0 = #xegpu.layout<inst_data = [1, 1, 4], lane_layout = [1, 4, 4], lane_data = [1, 1, 1]>} : vector<8x32xf16> to vector<8x1x32xf16>
func.func @shape_cast_insert_unit_dim_replicated_lanes() {
  %cst = arith.constant dense<0.000000e+00> : vector<8x32xf16>
  %0 = vector.shape_cast %cst : vector<8x32xf16> to vector<8x1x32xf16>
  %1 = xegpu.convert_layout %0
     <{target_layout = #xegpu.layout<inst_data = [1, 1, 4], lane_layout = [1, 4, 4], lane_data = [1, 1, 1]>}>
     : vector<8x1x32xf16>
  return
}
}

// -----
// A [1, 64] i4 row is too short for a transformed block (64 rows for i4), so
// the load stays a regular one with its own lane layout ([1, 16] / [1, 4])
// even though the consumer asks for [1, 16] / [1, 1]; the conflict is left to a
// convert_layout.
gpu.module @test {
  // CHECK-LABEL: load_nd_i4_row_stays_regular
  // CHECK: xegpu.load_nd {{.*}} <{layout = #xegpu.layout<inst_data = [1, 64], lane_layout = [1, 16], lane_data = [1, 4]>}>
  // CHECK-SAME: -> vector<1x64xi4>
  // CHECK: arith.extui {{.*}} {layout_result_0 = #xegpu.layout<inst_data = [1, 16], lane_layout = [1, 16], lane_data = [1, 1]>}
  gpu.func @load_nd_i4_row_stays_regular(%src: memref<32x512xi4>, %dst: memref<32x512xi32>) kernel {
    %t = xegpu.create_nd_tdesc %src : memref<32x512xi4> -> !xegpu.tensor_desc<1x64xi4>
    %v = xegpu.load_nd %t[0, 0] : !xegpu.tensor_desc<1x64xi4> -> vector<1x64xi4>
    %e = arith.extui %v : vector<1x64xi4> to vector<1x64xi32>
    %o = xegpu.create_nd_tdesc %dst : memref<32x512xi32> -> !xegpu.tensor_desc<1x64xi32>
    xegpu.store_nd %e, %o[0, 0] <{layout = #xegpu.layout<inst_data = [1, 16], lane_layout = [1, 16], lane_data = [1, 1]>}> : vector<1x64xi32>, !xegpu.tensor_desc<1x64xi32>
    gpu.return
  }
}

// -----
// A transposed i32 block load only supports height 16 (width 8), so the 32-row
// request is rejected and the load falls back to its own inst_data [16, 8].
gpu.module @test {
  // CHECK-LABEL: gpu.func @load_nd_transpose_i32_height_16_only(
  // CHECK: xegpu.create_nd_tdesc %{{.*}} : memref<32x8xi32> -> !xegpu.tensor_desc<32x8xi32, #xegpu.layout<inst_data = [16, 8], lane_layout = [16, 1], lane_data = [1, 1], order = [0, 1]>>
  // CHECK: %[[LOAD:.*]] = xegpu.load_nd %{{.*}}[0, 0] <{layout = #xegpu.layout<inst_data = [16, 8], lane_layout = [16, 1], lane_data = [1, 1], order = [0, 1]>}>
  // CHECK-SAME: -> vector<32x8xi32>
  // CHECK: %[[TRANS:.*]] = vector.transpose %[[LOAD]], [1, 0] {layout_result_0 = #xegpu.layout<inst_data = [8, 32], lane_layout = [1, 16], lane_data = [1, 1]>}
  // CHECK-SAME: : vector<32x8xi32> to vector<8x32xi32>
  // CHECK: xegpu.convert_layout %[[TRANS]] <{target_layout = #xegpu.layout<inst_data = [8, 32], lane_layout = [1, 16], lane_data = [1, 1]>}>
  gpu.func @load_nd_transpose_i32_height_16_only(%src: memref<32x8xi32>, %dst: memref<8x32xi32>) kernel {
    %0 = xegpu.create_nd_tdesc %src : memref<32x8xi32> -> !xegpu.tensor_desc<32x8xi32>
    %1 = xegpu.create_nd_tdesc %dst : memref<8x32xi32> -> !xegpu.tensor_desc<8x32xi32>
    %2 = xegpu.load_nd %0[0, 0] : !xegpu.tensor_desc<32x8xi32> -> vector<32x8xi32>
    %3 = vector.transpose %2, [1, 0] : vector<32x8xi32> to vector<8x32xi32>
    %4 = xegpu.convert_layout %3 <{target_layout = #xegpu.layout<inst_data = [8, 32]>}> : vector<8x32xi32>
    xegpu.store_nd %4, %1[0, 0] : vector<8x32xi32>, !xegpu.tensor_desc<8x32xi32>
    gpu.return
  }
}

// -----
// The broadcast + transpose give the reduction result a layout that slices
// dim 0, while the reduction removes dim 1. The two slices are the same layout
// once the parent's dims are swapped, so the reduction reuses it.
gpu.module @test {
// CHECK-LABEL: func.func @reduction_reuses_slice_on_other_dim(
// CHECK: vector.multi_reduction <add>
// CHECK-SAME: {layout_result_0 = #xegpu.slice<#xegpu.layout<inst_data = [16, 1], lane_layout = [16, 1], lane_data = [1, 1], order = [1, 0]>, dims = [1]>} [1]
// CHECK: vector.broadcast {{.*}} {layout_result_0 = #xegpu.layout<inst_data = [1, 16], lane_layout = [1, 16], lane_data = [1, 1], order = [0, 1]>}
func.func @reduction_reuses_slice_on_other_dim(%src: memref<32x16xf16>, %m: !xegpu.mem_desc<32x16xf16>) {
  %c0 = arith.constant 0 : index
  %t = xegpu.create_nd_tdesc %src : memref<32x16xf16> -> !xegpu.tensor_desc<32x16xf16>
  %x = xegpu.load_nd %t[%c0, %c0] : !xegpu.tensor_desc<32x16xf16> -> vector<32x16xf16>
  %init = arith.constant dense<0.0> : vector<32xf16>
  %r = vector.multi_reduction <add>, %x, %init [1] : vector<32x16xf16> to vector<32xf16>
  %b = vector.broadcast %r : vector<32xf16> to vector<16x32xf16>
  %bt = vector.transpose %b, [1, 0] : vector<16x32xf16> to vector<32x16xf16>
  xegpu.store_matrix %bt, %m[0, 0] <{layout = #xegpu.layout<inst_data = [16, 1], lane_layout = [16, 1], lane_data = [1, 1]>}> : vector<32x16xf16>, !xegpu.mem_desc<32x16xf16>
  return
}
}

// -----
// Do not inherit a larger inst_data[i] from the consumer when non-reduced
// dimension i is outside the two innermost dimensions. The lane distribution
// requires all dimensions outside the two innermost to have a unit extent.
// Dim 0 keeps inst_data 1 instead of the consumer's 2, while dim 1 takes the
// consumer's 8.
gpu.module @test {
// CHECK-LABEL: func.func @reduction_reused_parent_unit_leading_inst_data(
// CHECK: vector.multi_reduction <add>, %{{.*}}, %{{.*}} {layout_result_0 = #xegpu.slice<#xegpu.layout<inst_data = [1, 8, 16], lane_layout = [1, 1, 16], lane_data = [1, 1, 1]>, dims = [2]>} [2] : vector<4x8x32xf32> to vector<4x8xf32>
func.func @reduction_reused_parent_unit_leading_inst_data(%arg0: memref<4x8xf32>) {
  %src = arith.constant dense<1.000000e+00> : vector<4x8x32xf32>
  %cst = arith.constant dense<0.000000e+00> : vector<4x8xf32>
  %0 = vector.multi_reduction <add>, %src, %cst [2] : vector<4x8x32xf32> to vector<4x8xf32>
  %1 = xegpu.convert_layout %0 <{input_layout = #xegpu.slice<#xegpu.layout<inst_data = [2, 8, 16], lane_layout = [1, 1, 16], lane_data = [1, 1, 1]>, dims = [2]>, target_layout = #xegpu.slice<#xegpu.layout<inst_data = [2, 8, 16], lane_layout = [1, 1, 16], lane_data = [1, 1, 1]>, dims = [2]>}> : vector<4x8xf32>
  %c0 = arith.constant 0 : index
  vector.store %1, %arg0[%c0, %c0] : memref<4x8xf32>, vector<4x8xf32>
  return
}
}

// -----
// The quantization scale pattern: reduce each 32-element block, then broadcast
// the result back over the block with a broadcast, transpose, and shape_cast.
// The store's order = [0, 1] permutes into a non-default order for the
// reduction source, which must be kept.
gpu.module @test {
// CHECK-LABEL: func.func @reduction_reuses_slice_keeps_order(
// CHECK: vector.multi_reduction <maximumf>
// CHECK-SAME: {layout_result_0 = #xegpu.slice<#xegpu.layout<inst_data = [16, 1, 2], lane_layout = [16, 1, 1], lane_data = [1, 1, 2], order = [0, 2, 1]>, dims = [2]>} [2]
// CHECK: vector.broadcast {{.*}} {layout_result_0 = #xegpu.layout<inst_data = [32, 16, 1], lane_layout = [1, 16, 1], lane_data = [2, 1, 1], order = [1, 0, 2]>}
// CHECK: vector.transpose {{.*}} [1, 2, 0] {layout_result_0 = #xegpu.layout<inst_data = [16, 1, 32], lane_layout = [16, 1, 1], lane_data = [1, 1, 2], order = [0, 2, 1]>}
// CHECK: vector.shape_cast {{.*}} {layout_result_0 = #xegpu.layout<inst_data = [16, 32], lane_layout = [16, 1], lane_data = [1, 2], order = [0, 1]>}
func.func @reduction_reuses_slice_keeps_order(%src: memref<16x32x32xf16>, %m: !xegpu.mem_desc<16x1024xf16>) {
  %c0 = arith.constant 0 : index
  %t = xegpu.create_nd_tdesc %src : memref<16x32x32xf16> -> !xegpu.tensor_desc<16x32x32xf16>
  %x = xegpu.load_nd %t[%c0, %c0, %c0] : !xegpu.tensor_desc<16x32x32xf16> -> vector<16x32x32xf16>
  %init = arith.constant dense<0.0> : vector<16x32xf16>
  %amax = vector.multi_reduction <maximumf>, %x, %init [2] : vector<16x32x32xf16> to vector<16x32xf16>
  %b = vector.broadcast %amax : vector<16x32xf16> to vector<32x16x32xf16>
  %bt = vector.transpose %b, [1, 2, 0] : vector<32x16x32xf16> to vector<16x32x32xf16>
  %s = vector.shape_cast %bt : vector<16x32x32xf16> to vector<16x1024xf16>
  xegpu.store_matrix %s, %m[0, 0] <{layout = #xegpu.layout<inst_data = [16, 32], lane_layout = [16, 1], lane_data = [1, 2], order = [0, 1]>}> : vector<16x1024xf16>, !xegpu.mem_desc<16x1024xf16>
  return
}
}

// -----
// The load and both stores use two elements per lane here.
// Completing the second store's inst_data-only layout fixes that element count.
// The first store sees this constraint before the scan reaches the load.
gpu.module @test {
// CHECK-LABEL: func.func @load_store_matrix_row_major_contiguity(
// CHECK: %[[LOAD:.*]] = xegpu.load_matrix %{{.*}}[0, 0] <{layout = #xegpu.layout<inst_data = [1, 32], lane_layout = [1, 16], lane_data = [1, 2]>}>
// CHECK: %[[EXP:.*]] = math.exp %[[LOAD]] {layout_result_0 = #xegpu.layout<inst_data = [1, 32], lane_layout = [1, 16], lane_data = [1, 2]>}
// CHECK: xegpu.store_matrix %[[EXP]], %{{.*}}[0, 32] <{layout = #xegpu.layout<inst_data = [1, 32], lane_layout = [1, 16], lane_data = [1, 2]>}>
// CHECK-NOT: xegpu.convert_layout
// CHECK: xegpu.store_matrix %[[EXP]], %{{.*}}[0, 0] <{layout = #xegpu.layout<inst_data = [1, 32], lane_layout = [1, 16], lane_data = [1, 2]>}>
func.func @load_store_matrix_row_major_contiguity(%src: !xegpu.mem_desc<16x64xf32>,
    %dst: !xegpu.mem_desc<16x64xf32>, %dst2: !xegpu.mem_desc<16x64xf32>) {
  %v = xegpu.load_matrix %src[0, 0] : !xegpu.mem_desc<16x64xf32> -> vector<16x32xf32>
  %e = math.exp %v : vector<16x32xf32>
  xegpu.store_matrix %e, %dst[0, 32] : vector<16x32xf32>, !xegpu.mem_desc<16x64xf32>
  xegpu.store_matrix %e, %dst2[0, 0] <{layout = #xegpu.layout<inst_data = [1, 32]>}>
      : vector<16x32xf32>, !xegpu.mem_desc<16x64xf32>
  return
}
}

// -----
// The column-major load's innermost stride limits each lane to one element.
// The row-major store also writes one, matching the load's per-lane count.
gpu.module @test {
// CHECK-LABEL: func.func @load_matrix_col_major_capped(
// CHECK: %[[LOAD:.*]] = xegpu.load_matrix %{{.*}}[0, 0] <{layout = #xegpu.layout<inst_data = [1, 16], lane_layout = [1, 16], lane_data = [1, 1]>}>
// CHECK: xegpu.store_matrix %[[LOAD]], %{{.*}}[0, 0] <{layout = #xegpu.layout<inst_data = [1, 16], lane_layout = [1, 16], lane_data = [1, 1]>}>
func.func @load_matrix_col_major_capped(
    %src: !xegpu.mem_desc<16x64xf32, #xegpu.mem_layout<stride = [1, 16]>>,
    %dst: !xegpu.mem_desc<16x64xf32>) {
  %v = xegpu.load_matrix %src[0, 0]
      : !xegpu.mem_desc<16x64xf32, #xegpu.mem_layout<stride = [1, 16]>> -> vector<16x32xf32>
  xegpu.store_matrix %v, %dst[0, 0] : vector<16x32xf32>, !xegpu.mem_desc<16x64xf32>
  return
}
}

// -----
// With consecutive offsets and equal mask bits, each lane takes two elements.
gpu.module @test {
// CHECK-LABEL: func.func @gather_scatter_uniform_mask_contiguity(
// CHECK: %[[LOAD:.*]] = xegpu.load %{{.*}}[%{{.*}}], %{{.*}} <{contiguity = 32 : i64, layout = #xegpu.layout<inst_data = [32], lane_layout = [16], lane_data = [2]>}>
// CHECK: xegpu.store %[[LOAD]], %{{.*}}[%{{.*}}], %{{.*}} <{contiguity = 32 : i64, layout = #xegpu.layout<inst_data = [32], lane_layout = [16], lane_data = [2]>}>
func.func @gather_scatter_uniform_mask_contiguity(%src: memref<256xf32>, %dst: memref<256xf32>) {
  %offsets = vector.step : vector<32xindex>
  %mask = arith.constant dense<true> : vector<32xi1>
  %v = xegpu.load %src[%offsets], %mask
      : memref<256xf32>, vector<32xindex>, vector<32xi1> -> vector<32xf32>
  xegpu.store %v, %dst[%offsets], %mask
      : vector<32xf32>, memref<256xf32>, vector<32xindex>, vector<32xi1>
  return
}
}

// -----
// Unknown mask uniformity limits the load and store to one element per lane.
// Lowering uses one mask bit to gate the lane's entire access.
gpu.module @test {
// CHECK-LABEL: func.func @gather_scatter_non_uniform_mask(
// CHECK: %[[LOAD:.*]] = xegpu.load %{{.*}}[%{{.*}}], %{{.*}} <{contiguity = 32 : i64, layout = #xegpu.layout<inst_data = [16], lane_layout = [16], lane_data = [1]>}>
// CHECK: xegpu.store %[[LOAD]], %{{.*}}[%{{.*}}], %{{.*}} <{contiguity = 32 : i64, layout = #xegpu.layout<inst_data = [16], lane_layout = [16], lane_data = [1]>}>
func.func @gather_scatter_non_uniform_mask(%src: memref<256xf32>, %dst: memref<256xf32>,
    %mask: vector<32xi1>) {
  %offsets = vector.step : vector<32xindex>
  %v = xegpu.load %src[%offsets], %mask
      : memref<256xf32>, vector<32xindex>, vector<32xi1> -> vector<32xf32>
  xegpu.store %v, %dst[%offsets], %mask
      : vector<32xf32>, memref<256xf32>, vector<32xindex>, vector<32xi1>
  return
}
}

// -----
// Each lane writes two elements, keeping its access inside one 16-wide block.
// Six elements fit per lane, but six does not divide the block width.
gpu.module @test {
// CHECK-LABEL: func.func @store_matrix_chunk_tiles_blocks(
// CHECK: xegpu.store_matrix %{{.*}}, %{{.*}}[0, 0] <{layout = #xegpu.layout<inst_data = [1, 32], lane_layout = [1, 16], lane_data = [1, 2]>}>
func.func @store_matrix_chunk_tiles_blocks(
    %m: !xegpu.mem_desc<8x96xf32, #xegpu.mem_layout<block = [8, 16]>>) {
  %cst = arith.constant dense<1.0> : vector<8x96xf32>
  xegpu.store_matrix %cst, %m[0, 0]
      : vector<8x96xf32>, !xegpu.mem_desc<8x96xf32, #xegpu.mem_layout<block = [8, 16]>>
  return
}
}

// -----
// The load reads one element per lane despite its consumer requesting two.
// No larger chunk divides both the three-element run and the requested count.
gpu.module @test {
// CHECK-LABEL: func.func @load_matrix_chunk_tiles_runs(
// CHECK: xegpu.load_matrix %{{.*}}[0, 0] <{layout = #xegpu.layout<inst_data = [1, 16], lane_layout = [1, 16], lane_data = [1, 1]>}>
func.func @load_matrix_chunk_tiles_runs(
    %src: !xegpu.mem_desc<8x96xf32, #xegpu.mem_layout<block = [8, 3]>>,
    %dst: !xegpu.mem_desc<8x96xf32>) {
  %v = xegpu.load_matrix %src[0, 0]
      : !xegpu.mem_desc<8x96xf32, #xegpu.mem_layout<block = [8, 3]>> -> vector<8x96xf32>
  xegpu.store_matrix %v, %dst[0, 0] <{layout = #xegpu.layout<inst_data = [1, 32], lane_layout = [1, 16], lane_data = [1, 2]>}>
      : vector<8x96xf32>, !xegpu.mem_desc<8x96xf32>
  return
}
}

// -----
// Each lane gets two elements because the entire row forms one run.
// Columns [1, 33) stay inside one 64-wide block despite the unaligned offset.
gpu.module @test {
// CHECK-LABEL: func.func @store_matrix_blocked_fits_one_block(
// CHECK: xegpu.store_matrix %{{.*}}, %{{.*}}[0, 1] <{layout = #xegpu.layout<inst_data = [1, 32], lane_layout = [1, 16], lane_data = [1, 2]>
func.func @store_matrix_blocked_fits_one_block(
    %m: !xegpu.mem_desc<8x128xf32, #xegpu.mem_layout<block = [8, 64]>>) {
  %cst = arith.constant dense<1.0> : vector<8x32xf32>
  xegpu.store_matrix %cst, %m[0, 1]
      : vector<8x32xf32>, !xegpu.mem_desc<8x128xf32, #xegpu.mem_layout<block = [8, 64]>>
  return
}
}

// -----
// Offset 4 limits this 128-wide row to four elements per lane.
// gcd(128, 16, 4) gives four-element runs that stay inside 16-wide blocks.
// The negative-offset store instead uses only one element in each lane.
// Blocked addressing divides by 16 and rounds the result toward zero.
// Negative offsets therefore need not have block edges at multiples of 16.
gpu.module @test {
// CHECK-LABEL: func.func @store_matrix_blocked_misaligned(
// CHECK: xegpu.store_matrix %{{.*}}, %{{.*}}[0, 4] <{layout = #xegpu.layout<inst_data = [1, 64], lane_layout = [1, 16], lane_data = [1, 4]>
// CHECK: xegpu.store_matrix %{{.*}}, %{{.*}}[0, -16] <{layout = #xegpu.layout<inst_data = [1, 16], lane_layout = [1, 16], lane_data = [1, 1]>
func.func @store_matrix_blocked_misaligned(
    %m: !xegpu.mem_desc<8x256xf32, #xegpu.mem_layout<block = [8, 16]>>) {
  %cst = arith.constant dense<1.0> : vector<8x128xf32>
  xegpu.store_matrix %cst, %m[0, 4]
      : vector<8x128xf32>, !xegpu.mem_desc<8x256xf32, #xegpu.mem_layout<block = [8, 16]>>
  xegpu.store_matrix %cst, %m[0, -16]
      : vector<8x128xf32>, !xegpu.mem_desc<8x256xf32, #xegpu.mem_layout<block = [8, 16]>>
  return
}
}

// -----
// All three stores use two elements per lane, matching the anchored store.
// Without lane_data, convert_layout connects the chunk choices on both sides.
// The original convert_layout attributes keep store visit order from changing
// these constraints.
gpu.module @test {
// CHECK-LABEL: func.func @convert_layout_without_lane_data(
// CHECK: %[[V:.*]] = xegpu.load_matrix {{.*}}lane_data = [1, 2]>}>
// CHECK-NEXT: xegpu.store_matrix %[[V]], {{.*}}lane_data = [1, 2]>}>
// CHECK-NEXT: %[[W:.*]] = xegpu.convert_layout %[[V]] {{.*}}lane_data = [1, 2]>}>
// CHECK-NEXT: xegpu.store_matrix %[[V]], {{.*}}lane_data = [1, 2]>}>
// CHECK-NEXT: xegpu.store_matrix %[[W]], {{.*}}lane_data = [1, 2]>}>
func.func @convert_layout_without_lane_data(%src: !xegpu.mem_desc<1x64xf32>,
    %a: !xegpu.mem_desc<1x64xf32>, %b: !xegpu.mem_desc<1x64xf32>,
    %c: !xegpu.mem_desc<1x64xf32>) {
  %v = xegpu.load_matrix %src[0, 0] : !xegpu.mem_desc<1x64xf32> -> vector<1x32xf32>
  xegpu.store_matrix %v, %a[0, 0] : vector<1x32xf32>, !xegpu.mem_desc<1x64xf32>
  %w = xegpu.convert_layout %v <{target_layout = #xegpu.layout<inst_data = [1, 32]>}>
      : vector<1x32xf32>
  xegpu.store_matrix %v, %b[0, 0] : vector<1x32xf32>, !xegpu.mem_desc<1x64xf32>
  xegpu.store_matrix %w, %c[0, 0]
      <{layout = #xegpu.layout<inst_data = [1, 32], lane_layout = [1, 16], lane_data = [1, 2]>}>
      : vector<1x32xf32>, !xegpu.mem_desc<1x64xf32>
  return
}
}

// -----
// An unknown blocked offset limits the store to one element per lane.
// Any larger chunk could cross a block edge at that offset.
gpu.module @test {
// CHECK-LABEL: func.func @store_matrix_blocked_dynamic_offset(
// CHECK: xegpu.store_matrix %{{.*}}, %{{.*}}[0, %{{.*}}] <{layout = #xegpu.layout<inst_data = [1, 16], lane_layout = [1, 16], lane_data = [1, 1]>
func.func @store_matrix_blocked_dynamic_offset(
    %m: !xegpu.mem_desc<8x256xf32, #xegpu.mem_layout<block = [8, 16]>>, %x: index) {
  %cst = arith.constant dense<1.0> : vector<8x128xf32>
  xegpu.store_matrix %cst, %m[0, %x]
      : vector<8x128xf32>, !xegpu.mem_desc<8x256xf32, #xegpu.mem_layout<block = [8, 16]>>, index
  return
}
}

// -----
// subgroup_block_io requires one element per lane despite the 16-wide memory blocks.
// Its block store gives lane k the elements k, k + 16, ...
// That distribution does not match adjacent elements packed into each lane.
gpu.module @test {
// CHECK-LABEL: func.func @store_matrix_block_io(
// CHECK: xegpu.store_matrix %{{.*}}, %{{.*}}[0, 0] <{layout = #xegpu.layout<inst_data = [1, 16], lane_layout = [1, 16], lane_data = [1, 1]>, subgroup_block_io}>
func.func @store_matrix_block_io(
    %m: !xegpu.mem_desc<8x64xf32, #xegpu.mem_layout<block = [1, 16]>>) {
  %cst = arith.constant dense<1.0> : vector<1x32xf32>
  xegpu.store_matrix %cst, %m[0, 0] <{subgroup_block_io}>
      : vector<1x32xf32>, !xegpu.mem_desc<8x64xf32, #xegpu.mem_layout<block = [1, 16]>>
  return
}
}

// -----
// Invalid block sizes and list lengths fall back to one element per lane.
// The type verifier accepts these descriptors, so layout propagation checks them.
gpu.module @test {
// CHECK-LABEL: func.func @store_matrix_malformed_blocks(
// CHECK-COUNT-2: xegpu.store_matrix %{{.*}}, %{{.*}}[0, 0] <{layout = #xegpu.layout<inst_data = [1, 16], lane_layout = [1, 16], lane_data = [1, 1]>}>
func.func @store_matrix_malformed_blocks(
    %a: !xegpu.mem_desc<8x128xf32, #xegpu.mem_layout<block = [8, 0]>>,
    %b: !xegpu.mem_desc<8x128xf32, #xegpu.mem_layout<block = [16]>>) {
  %cst = arith.constant dense<1.0> : vector<8x32xf32>
  xegpu.store_matrix %cst, %a[0, 0]
      : vector<8x32xf32>, !xegpu.mem_desc<8x128xf32, #xegpu.mem_layout<block = [8, 0]>>
  xegpu.store_matrix %cst, %b[0, 0]
      : vector<8x32xf32>, !xegpu.mem_desc<8x128xf32, #xegpu.mem_layout<block = [16]>>
  return
}
}

// -----
// The store keeps the load's anchored lane_data = [1, 2].
// The i8-to-i16 extension preserves these two-element chunks in the innermost dimension.
gpu.module @test {
// CHECK-LABEL: func.func @store_matrix_matches_anchored_load_nd(
// CHECK: %[[EXT:.*]] = arith.extsi %{{.*}} {layout_result_0 = #xegpu.layout<inst_data = [1, 32], lane_layout = [1, 16], lane_data = [1, 2]>}
// CHECK: xegpu.store_matrix %[[EXT]], %{{.*}}[0, 0] <{layout = #xegpu.layout<inst_data = [1, 32], lane_layout = [1, 16], lane_data = [1, 2]>}>
func.func @store_matrix_matches_anchored_load_nd(%src: memref<8x32xi8>, %dst: !xegpu.mem_desc<8x32xi16>) {
  %td = xegpu.create_nd_tdesc %src : memref<8x32xi8> -> !xegpu.tensor_desc<8x32xi8>
  %v = xegpu.load_nd %td[0, 0] <{layout = #xegpu.layout<inst_data = [8, 32], lane_layout = [1, 16], lane_data = [1, 2]>}> : !xegpu.tensor_desc<8x32xi8> -> vector<8x32xi8>
  %w = arith.extsi %v : vector<8x32xi8> to vector<8x32xi16>
  xegpu.store_matrix %w, %dst[0, 0] : vector<8x32xi16>, !xegpu.mem_desc<8x32xi16>
  return
}
}

// -----
// Native 2D block-load packing groups two i8 elements in each lane.
// Propagate that two-element chunk to the store and the unanchored load.
gpu.module @test {
// CHECK-LABEL: func.func @store_matrix_matches_native_load_nd(
// CHECK: xegpu.load_nd %{{.*}}[0, 0] <{layout = #xegpu.layout<inst_data = [1, 32], lane_layout = [1, 16], lane_data = [1, 2]>}>
// CHECK: xegpu.store_matrix %{{.*}}, %{{.*}}[0, 0] <{layout = #xegpu.layout<inst_data = [1, 32], lane_layout = [1, 16], lane_data = [1, 2]>}>
func.func @store_matrix_matches_native_load_nd(%src: memref<8x32xi8>, %dst: !xegpu.mem_desc<8x32xi16>) {
  %td = xegpu.create_nd_tdesc %src : memref<8x32xi8> -> !xegpu.tensor_desc<8x32xi8>
  %v = xegpu.load_nd %td[0, 0] : !xegpu.tensor_desc<8x32xi8> -> vector<8x32xi8>
  %w = arith.extsi %v : vector<8x32xi8> to vector<8x32xi16>
  xegpu.store_matrix %w, %dst[0, 0] : vector<8x32xi16>, !xegpu.mem_desc<8x32xi16>
  return
}
}

// -----
// The store of the extended value uses one element per lane.
// The load also feeds dpas_mx, which limits the shared chunk to 1.
gpu.module @test {
// CHECK-LABEL: func.func @store_matrix_load_nd_with_other_user(
// CHECK: xegpu.load_nd %{{.*}}[0, 0] <{layout = #xegpu.layout<inst_data = [32, 16], lane_layout = [1, 16], lane_data = [4, 1]>}>
// CHECK: xegpu.store_matrix %{{.*}}, %{{.*}}[0, 0] <{layout = #xegpu.layout<inst_data = [1, 16], lane_layout = [1, 16], lane_data = [1, 1]>}> : vector<32x32xf16>
func.func @store_matrix_load_nd_with_other_user(%src: memref<32x32xf8E5M2>,
    %lhs: vector<8x32xf8E5M2>, %dst1: !xegpu.mem_desc<8x32xbf16>,
    %dst2: !xegpu.mem_desc<32x32xf16>) {
  %td = xegpu.create_nd_tdesc %src : memref<32x32xf8E5M2> -> !xegpu.tensor_desc<32x32xf8E5M2>
  %v = xegpu.load_nd %td[0, 0] : !xegpu.tensor_desc<32x32xf8E5M2> -> vector<32x32xf8E5M2>
  %acc = arith.constant dense<0.0> : vector<8x32xbf16>
  %sa = arith.constant dense<1.0> : vector<8x1xf8E8M0FNU>
  %sb = arith.constant dense<1.0> : vector<1x32xf8E8M0FNU>
  %c = xegpu.dpas_mx %lhs, %v, %acc scale_a = %sa scale_b = %sb
      : (vector<8x32xf8E5M2>, vector<32x32xf8E5M2>, vector<8x32xbf16>,
         vector<8x1xf8E8M0FNU>, vector<1x32xf8E8M0FNU>) -> vector<8x32xbf16>
  xegpu.store_matrix %c, %dst1[0, 0] : vector<8x32xbf16>, !xegpu.mem_desc<8x32xbf16>
  %w = arith.extf %v : vector<32x32xf8E5M2> to vector<32x32xf16>
  xegpu.store_matrix %w, %dst2[0, 0] : vector<32x32xf16>, !xegpu.mem_desc<32x32xf16>
  return
}
}
