// RUN: mlir-opt -convert-xegpu-to-xevm -canonicalize %s | FileCheck %s

gpu.module @load_store_check {
    // CHECK-LABEL: gpu.func @load_store_matrix_a
    // CHECK-SAME: %[[ARG0:.*]]: memref<16x128xi4, 1>, %[[ARG1:.*]]: memref<16x128xi4, 1>
    // CHECK-SAME: %[[B:[a-zA-Z0-9_]+]]: index
    gpu.func @load_store_matrix_a(%src: memref<16x128xi4, 1>, %dst: memref<16x128xi4, 1>,
                                  %src_batch: memref<4x16x128xi4, 1>, %dst_batch: memref<4x16x128xi4, 1>,
                                  %b: index) kernel {
        // CHECK-DAG: %[[C64_I32:.*]] = arith.constant 64 : i32
        // CHECK-DAG: %[[C8_I32:.*]] = arith.constant 8 : i32
        // CHECK-DAG: %[[CST:.*]] = arith.constant dense<0> : vector<4xi64>
        // CHECK-DAG: %[[C16_I32:.*]] = arith.constant 16 : i32
        // CHECK-DAG: %[[C128_I32:.*]] = arith.constant 128 : i32
        // CHECK: %[[SRCCE:.*]] = memref.memory_space_cast %[[ARG0]]
        // CHECK: %[[SRCINDEX:.*]] = memref.extract_aligned_pointer_as_index %[[SRCCE]]
        // CHECK: %[[SRCPTR64:.*]] = arith.index_castui %[[SRCINDEX]] : index to i64
        %srcce = memref.memory_space_cast %src : memref<16x128xi4, 1> to memref<16x128xi4>
        // CHECK: %[[DSTTE:.*]] = memref.memory_space_cast %[[ARG1]]
        // CHECK: %[[DSTINDEX:.*]] = memref.extract_aligned_pointer_as_index %[[DSTTE]]
        // CHECK: %[[DSTPTR64:.*]] = arith.index_castui %[[DSTINDEX]] : index to i64
        %dstte = memref.memory_space_cast %dst : memref<16x128xi4, 1> to memref<16x128xi4>

        // CHECK: %[[PAYLOAD_SRC:.*]] = vector.insert %[[SRCPTR64]], %[[CST]] [0] : i64 into vector<4xi64>
        // CHECK: %[[BITCAST1_SRC:.*]] = vector.bitcast %[[PAYLOAD_SRC]] : vector<4xi64> to vector<8xi32>
        // CHECK: %[[PAYLOAD1_SRC:.*]] = vector.insert %[[C128_I32]], %[[BITCAST1_SRC]] [2] : i32 into vector<8xi32>
        // CHECK: %[[PAYLOAD2_SRC:.*]] = vector.insert %[[C16_I32]], %[[PAYLOAD1_SRC]] [3] : i32 into vector<8xi32>
        // CHECK: %[[PAYLOAD3_SRC:.*]] = vector.insert %[[C128_I32]], %[[PAYLOAD2_SRC]] [4] : i32 into vector<8xi32>
        %src_tdesc = xegpu.create_nd_tdesc %srcce : memref<16x128xi4> -> !xegpu.tensor_desc<8x64xi4>

        // CHECK: %[[BITCAST2:.*]] = vector.bitcast %[[PAYLOAD3_SRC]] : vector<8xi32> to vector<4xi64>
        // CHECK: %[[SRCPTR64:.*]] = vector.extract %[[BITCAST2]][0] : i64 from vector<4xi64>
        // CHECK: %[[SRCLLVMPTR:.*]] = llvm.inttoptr %[[SRCPTR64]] : i64 to !llvm.ptr<1>
        // CHECK: %[[LOADED:.*]] = xevm.blockload2d %[[SRCLLVMPTR]], %[[C64_I32]],
        // CHECK-SAME: %[[C16_I32]], %[[C64_I32]], %[[C16_I32]], %[[C8_I32]] <{
        // CHECK-SAME:   cache_control = #xevm.load_cache_control<L1c_L2uc_L3c>, elem_size_in_bits = 16 : i32,
        // CHECK-SAME:   pack_register = false, tile_height = 8 : i32, tile_width = 16 : i32, transpose = false,
        // CHECK-SAME:   v_blocks = 1 : i32}> : (!llvm.ptr<1>, i32, i32, i32, i32, i32) -> vector<8xi16>
        %loaded = xegpu.load_nd %src_tdesc[8, 64] <{l1_hint = #xegpu.cache_hint<cached>, l2_hint = #xegpu.cache_hint<uncached>}>
            : !xegpu.tensor_desc<8x64xi4> -> vector<32xi4>

        // CHECK: %[[PAYLOAD_DST:.*]] = vector.insert %[[DSTPTR64]], %[[CST]] [0] : i64 into vector<4xi64>
        // CHECK: %[[BITCAST1_DST:.*]] = vector.bitcast %[[PAYLOAD_DST]] : vector<4xi64> to vector<8xi32>
        // CHECK: %[[PAYLOAD1_DST:.*]] = vector.insert %[[C128_I32]], %[[BITCAST1_DST]] [2] : i32 into vector<8xi32>
        // CHECK: %[[PAYLOAD2_DST:.*]] = vector.insert %[[C16_I32]], %[[PAYLOAD1_DST]] [3] : i32 into vector<8xi32>
        // CHECK: %[[PAYLOAD3_DST:.*]] = vector.insert %[[C128_I32]], %[[PAYLOAD2_DST]] [4] : i32 into vector<8xi32>
        %dst_tdesc = xegpu.create_nd_tdesc %dstte : memref<16x128xi4> -> !xegpu.tensor_desc<8x64xi4, #xegpu.block_tdesc_attr<memory_space = global>>

        // CHECK: %[[BITCAST2_DST:.*]] = vector.bitcast %[[PAYLOAD3_DST]] : vector<8xi32> to vector<4xi64>
        // CHECK: %[[DSTPTR64:.*]] = vector.extract %[[BITCAST2_DST]][0] : i64 from vector<4xi64>
        // CHECK: %[[DSTLLVMPTR:.*]] = llvm.inttoptr %[[DSTPTR64]] : i64 to !llvm.ptr<1>
        // CHECK: xevm.blockstore2d %[[DSTLLVMPTR]], %[[C64_I32]], %[[C16_I32]],
        // CHECK-SAME:  %[[C64_I32]], %[[C16_I32]], %[[C8_I32]], %[[LOADED]] <{
        // CHECK-SAME:    cache_control = #xevm.store_cache_control<L1wb_L2uc_L3wb>, elem_size_in_bits = 16 : i32,
        // CHECK-SAME:    tile_height = 8 : i32, tile_width = 16 : i32}> : (!llvm.ptr<1>, i32, i32, i32, i32, i32, vector<8xi16>)
        xegpu.store_nd %loaded, %dst_tdesc[8, 64] <{l1_hint = #xegpu.cache_hint<write_back>, l2_hint = #xegpu.cache_hint<uncached>}>
            : vector<32xi4>, !xegpu.tensor_desc<8x64xi4, #xegpu.block_tdesc_attr<memory_space = global>>

        // Leading (batch) dims of size 1 move the row in the flattened plane:
        // offset [%b, 8, 64] of a 4x16x128 source is row 16 * %b + 8, and the
        // plane has 4 * 16 = 64 rows.
        %srcb_ce = memref.memory_space_cast %src_batch : memref<4x16x128xi4, 1> to memref<4x16x128xi4>
        %dstb_ce = memref.memory_space_cast %dst_batch : memref<4x16x128xi4, 1> to memref<4x16x128xi4>
        %srcb_tdesc = xegpu.create_nd_tdesc %srcb_ce : memref<4x16x128xi4> -> !xegpu.tensor_desc<1x8x64xi4>
        // CHECK: %[[LB:.*]] = arith.index_cast %[[B]] : index to i32
        // CHECK: %[[LROWS:.*]] = arith.muli %[[LB]], %[[C16_I32]] : i32
        // CHECK: %[[LROW:.*]] = arith.addi %[[LROWS]], %[[C8_I32]] : i32
        // CHECK: %[[LOADEDB:.*]] = xevm.blockload2d %{{.*}}, %[[C64_I32]], %[[C64_I32]], %[[C64_I32]], %[[C16_I32]], %[[LROW]] <{
        // CHECK-SAME: elem_size_in_bits = 16 : i32, pack_register = false, tile_height = 8 : i32, tile_width = 16 : i32
        %loadedb = xegpu.load_nd %srcb_tdesc[%b, 8, 64] : !xegpu.tensor_desc<1x8x64xi4> -> vector<32xi4>
        %dstb_tdesc = xegpu.create_nd_tdesc %dstb_ce : memref<4x16x128xi4> -> !xegpu.tensor_desc<1x8x64xi4>
        // CHECK: %[[SB:.*]] = arith.index_cast %[[B]] : index to i32
        // CHECK: %[[SROWS:.*]] = arith.muli %[[SB]], %[[C16_I32]] : i32
        // CHECK: %[[SROW:.*]] = arith.addi %[[SROWS]], %[[C8_I32]] : i32
        // CHECK: xevm.blockstore2d %{{.*}}, %[[C64_I32]], %[[C64_I32]], %[[C64_I32]], %[[C16_I32]], %[[SROW]], %[[LOADEDB]] <{
        // CHECK-SAME: elem_size_in_bits = 16 : i32, tile_height = 8 : i32, tile_width = 16 : i32
        xegpu.store_nd %loadedb, %dstb_tdesc[%b, 8, 64] : vector<32xi4>, !xegpu.tensor_desc<1x8x64xi4>
        // CHECK: %[[PB:.*]] = arith.index_cast %[[B]] : index to i32
        // CHECK: %[[PROWS:.*]] = arith.muli %[[PB]], %[[C16_I32]] : i32
        // CHECK: %[[PROW:.*]] = arith.addi %[[PROWS]], %[[C8_I32]] : i32
        // CHECK: xevm.blockprefetch2d %{{.*}}, %[[C64_I32]], %[[C64_I32]], %[[C64_I32]], %[[C16_I32]], %[[PROW]] <{
        // CHECK-SAME: elem_size_in_bits = 16 : i32, tile_height = 8 : i32, tile_width = 16 : i32
        xegpu.prefetch_nd %srcb_tdesc[%b, 8, 64] : !xegpu.tensor_desc<1x8x64xi4>
        gpu.return
    }

    // CHECK-LABEL: gpu.func @load_matrix_b_request_pack
    // CHECK-SAME: %[[DYN:[a-zA-Z0-9_]+]]: memref<?x?xi4>, %[[ROW:[a-zA-Z0-9_]+]]: index)
    gpu.func @load_matrix_b_request_pack(%src: memref<64x128xi4, 1>, %dst: memref<64x128xi4, 1>,
                                         %dyn: memref<?x?xi4>, %row: index) kernel {
        // CHECK-DAG: %[[C16_I32:.*]] = arith.constant 16 : i32
        // CHECK-DAG: %[[C32_I32:.*]] = arith.constant 32 : i32
        // CHECK-DAG: %[[C64_I32:.*]] = arith.constant 64 : i32
        // CHECK-DAG: %[[C16_I64:.*]] = arith.constant 16 : i64
        // CHECK-DAG: %[[C64_I64:.*]] = arith.constant 64 : i64
        // CHECK-DAG: %[[C0_I32:.*]] = arith.constant 0 : i32
        // CHECK-DAG: %[[C48_I32:.*]] = arith.constant 48 : i32
        // CHECK-DAG: %[[C0_I8:.*]] = arith.constant 0 : i8
        // CHECK-DAG: %[[C1_I32:.*]] = arith.constant 1 : i32
        %srcce = memref.memory_space_cast %src : memref<64x128xi4, 1> to memref<64x128xi4>
        %dstte = memref.memory_space_cast %dst : memref<64x128xi4, 1> to memref<64x128xi4>

        %src_tdesc = xegpu.create_nd_tdesc %srcce : memref<64x128xi4> -> !xegpu.tensor_desc<32x32xi4>

        // CHECK: xevm.blockload2d %{{.*}}, %[[C64_I32]], %[[C64_I32]], %[[C64_I32]], %[[C16_I32]], %[[C32_I32]] <{
        // CHECK-SAME:   cache_control = #xevm.load_cache_control<L1c_L2uc_L3c>, elem_size_in_bits = 8 : i32,
        // CHECK-SAME:   pack_register = true, tile_height = 32 : i32, tile_width = 16 : i32, transpose = false,
        // CHECK-SAME:   v_blocks = 1 : i32}> : (!llvm.ptr<1>, i32, i32, i32, i32, i32) -> vector<8xi32>
        %loaded = xegpu.load_nd %src_tdesc[32, 32] <{packed, l1_hint = #xegpu.cache_hint<cached>, l2_hint = #xegpu.cache_hint<uncached>}>
            : !xegpu.tensor_desc<32x32xi4> -> vector<64xi4>

        %c32 = arith.constant 32 : index
        %c0 = arith.constant 0 : index
        vector.store %loaded, %dstte[%c32, %c0] : memref<64x128xi4>, vector<64xi4>

        // A one-row tile with one byte per lane is read with a 1D block read.
        // The pitch (128 i4) and the column offset (32 i4) are scaled to bytes.
        // CHECK: %[[ROW_BASE:.*]] = vector.extract %{{.*}}[0] : i64 from vector<4xi64>
        // CHECK: %[[ROW_I32:.*]] = arith.index_cast %[[ROW]] : index to i32
        // CHECK: %[[ROW_I64:.*]] = arith.extsi %[[ROW_I32]] : i32 to i64
        // CHECK: %[[ROW_OFF:.*]] = arith.muli %[[ROW_I64]], %[[C64_I64]] : i64
        // CHECK: %[[OFF:.*]] = arith.addi %[[ROW_OFF]], %[[C16_I64]] : i64
        // CHECK: %[[ADDR:.*]] = arith.addi %[[ROW_BASE]], %[[OFF]] : i64
        // CHECK: %[[PTR:.*]] = llvm.inttoptr %[[ADDR]] : i64 to !llvm.ptr<1>
        // CHECK: %[[BYTE:.*]] = xevm.blockload %[[PTR]] <{
        // CHECK-SAME:   cache_control = #xevm.load_cache_control<L1c_L2uc_L3c>}> : (!llvm.ptr<1>) -> i8
        // CHECK: %[[VEC:.*]] = vector.broadcast %[[BYTE]] : i8 to vector<1xi8>
        // CHECK: %[[ROW_LOADED:.*]] = vector.bitcast %[[VEC]] : vector<1xi8> to vector<2xi4>
        // CHECK: vector.store %[[ROW_LOADED]], %{{.*}}[%[[ROW]], %{{.*}}]
        %row_tdesc = xegpu.create_nd_tdesc %srcce : memref<64x128xi4>
            -> !xegpu.tensor_desc<1x32xi4, #xegpu.block_tdesc_attr<boundary_check = false>>
        %row_loaded = xegpu.load_nd %row_tdesc[%row, 32] <{l1_hint = #xegpu.cache_hint<cached>, l2_hint = #xegpu.cache_hint<uncached>}>
            : !xegpu.tensor_desc<1x32xi4, #xegpu.block_tdesc_attr<boundary_check = false>> -> vector<2xi4>
        vector.store %row_loaded, %dstte[%row, %c0] : memref<64x128xi4>, vector<2xi4>

        // The same row with a boundary check, read through a 32x96 view, is a
        // byte gather. Lane i loads byte 16 + i of the row. A lane outside the
        // 32 rows or the 48 bytes of a row reads the base instead, and a
        // select puts 0 in its result.
        // CHECK: %[[G_BASE:.*]] = vector.extract %{{.*}}[0] : i64 from vector<4xi64>
        // CHECK: %[[G_ROW:.*]] = arith.index_cast %[[ROW]] : index to i32
        // CHECK: %[[LANE:.*]] = gpu.lane_id
        // CHECK: %[[LANE_I32:.*]] = arith.index_cast %[[LANE]] : index to i32
        // CHECK: %[[COL:.*]] = arith.addi %[[LANE_I32]], %[[C16_I32]] : i32
        // CHECK: %[[G_ROW_I64:.*]] = arith.extsi %[[G_ROW]] : i32 to i64
        // CHECK: %[[G_ROW_OFF:.*]] = arith.muli %[[G_ROW_I64]], %[[C64_I64]] : i64
        // CHECK: %[[COL_I64:.*]] = arith.extsi %[[COL]] : i32 to i64
        // CHECK: %[[G_OFF:.*]] = arith.addi %[[G_ROW_OFF]], %[[COL_I64]] : i64
        // CHECK: %[[G_ADDR:.*]] = arith.addi %[[G_BASE]], %[[G_OFF]] : i64
        // CHECK: %[[ROW_GE:.*]] = arith.cmpi sge, %[[G_ROW]], %[[C0_I32]] : i32
        // CHECK: %[[ROW_LT:.*]] = arith.cmpi slt, %[[G_ROW]], %[[C32_I32]] : i32
        // CHECK: %[[ROW_IN:.*]] = arith.andi %[[ROW_GE]], %[[ROW_LT]] : i1
        // CHECK: %[[COL_GE:.*]] = arith.cmpi sge, %[[COL]], %[[C0_I32]] : i32
        // CHECK: %[[COL_LT:.*]] = arith.cmpi slt, %[[COL]], %[[C48_I32]] : i32
        // CHECK: %[[COL_IN:.*]] = arith.andi %[[COL_GE]], %[[COL_LT]] : i1
        // CHECK: %[[IN:.*]] = arith.andi %[[ROW_IN]], %[[COL_IN]] : i1
        // CHECK: %[[SAFE:.*]] = arith.select %[[IN]], %[[G_ADDR]], %[[G_BASE]] : i64
        // CHECK: %[[G_PTR:.*]] = llvm.inttoptr %[[SAFE]] : i64 to !llvm.ptr<1>
        // CHECK: %[[G_BYTE:.*]] = llvm.load %[[G_PTR]] {cache_control = #xevm.load_cache_control<L1c_L2uc_L3c>} : !llvm.ptr<1> -> i8
        // CHECK: %[[G_SEL:.*]] = arith.select %[[IN]], %[[G_BYTE]], %[[C0_I8]] : i8
        // CHECK: %[[G_VEC:.*]] = vector.broadcast %[[G_SEL]] : i8 to vector<1xi8>
        // CHECK: %[[G_LOADED:.*]] = vector.bitcast %[[G_VEC]] : vector<1xi8> to vector<2xi4>
        // CHECK: vector.store %[[G_LOADED]]
        %row_src = memref.subview %srcce[0, 0] [32, 96] [1, 1]
            : memref<64x128xi4> to memref<32x96xi4, strided<[128, 1]>>
        %row_tdesc_bc = xegpu.create_nd_tdesc %row_src
            : memref<32x96xi4, strided<[128, 1]>> -> !xegpu.tensor_desc<1x32xi4>
        %row_gathered = xegpu.load_nd %row_tdesc_bc[%row, 32] <{l1_hint = #xegpu.cache_hint<cached>, l2_hint = #xegpu.cache_hint<uncached>}>
            : !xegpu.tensor_desc<1x32xi4> -> vector<2xi4>
        vector.store %row_gathered, %dstte[%row, %c0] : memref<64x128xi4>, vector<2xi4>

        // Column 2 starts one byte into the row, which is not 4 byte aligned,
        // so it is a byte gather. There is no boundary check, so there is no
        // bounds test and no select.
        // CHECK: %[[U_LANE:.*]] = gpu.lane_id
        // CHECK-NOT: arith.select
        // CHECK: %[[U_BYTE:.*]] = llvm.load %{{.*}} {cache_control = #xevm.load_cache_control<L1c_L2uc_L3c>} : !llvm.ptr<1> -> i8
        // CHECK-NOT: arith.select
        // CHECK: vector.broadcast %[[U_BYTE]] : i8 to vector<1xi8>
        %row_unaligned = xegpu.load_nd %row_tdesc[%row, 2] <{l1_hint = #xegpu.cache_hint<cached>, l2_hint = #xegpu.cache_hint<uncached>}>
            : !xegpu.tensor_desc<1x32xi4, #xegpu.block_tdesc_attr<boundary_check = false>> -> vector<2xi4>
        vector.store %row_unaligned, %dstte[%row, %c0] : memref<64x128xi4>, vector<2xi4>

        // A dynamic source works the same way. The gather uses the run-time
        // height, width and pitch. The width and the pitch are halved to get
        // bytes.
        // CHECK: %{{.*}}, %{{.*}}, %[[D_SIZES:[a-zA-Z0-9_]+]]:2, %[[D_STRIDES:[a-zA-Z0-9_]+]]:2 = memref.extract_strided_metadata %[[DYN]]
        // CHECK-DAG: %[[D_W:.*]] = arith.index_cast %[[D_SIZES]]#1 : index to i32
        // CHECK-DAG: %[[D_P:.*]] = arith.index_cast %[[D_STRIDES]]#0 : index to i32
        // CHECK-DAG: %[[D_H:.*]] = arith.index_cast %[[D_SIZES]]#0 : index to i32
        // CHECK: %[[D_ROW:.*]] = arith.index_cast %[[ROW]] : index to i32
        // CHECK: %[[D_WB:.*]] = arith.shrsi %[[D_W]], %[[C1_I32]] : i32
        // CHECK: %[[D_PB:.*]] = arith.shrsi %[[D_P]], %[[C1_I32]] : i32
        // CHECK: %[[D_LANE:.*]] = gpu.lane_id
        // CHECK: %[[D_LANE_I32:.*]] = arith.index_cast %[[D_LANE]] : index to i32
        // CHECK: %[[D_COL:.*]] = arith.addi %[[D_LANE_I32]], %[[C16_I32]] : i32
        // CHECK: %[[D_ROW_I64:.*]] = arith.extsi %[[D_ROW]] : i32 to i64
        // CHECK: %[[D_PB_I64:.*]] = arith.extsi %[[D_PB]] : i32 to i64
        // CHECK: arith.muli %[[D_ROW_I64]], %[[D_PB_I64]] : i64
        // CHECK: arith.cmpi slt, %[[D_ROW]], %[[D_H]] : i32
        // CHECK: arith.cmpi slt, %[[D_COL]], %[[D_WB]] : i32
        // CHECK: llvm.load %{{.*}} {cache_control = #xevm.load_cache_control<Use_Default>} : !llvm.ptr<1> -> i8
        %dyn_tdesc = xegpu.create_nd_tdesc %dyn : memref<?x?xi4> -> !xegpu.tensor_desc<1x32xi4>
        %dyn_gathered = xegpu.load_nd %dyn_tdesc[%row, 32] : !xegpu.tensor_desc<1x32xi4> -> vector<2xi4>
        vector.store %dyn_gathered, %dstte[%row, %c0] : memref<64x128xi4>, vector<2xi4>
        gpu.return
    }
}
