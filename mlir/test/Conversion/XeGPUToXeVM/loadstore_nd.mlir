// RUN: mlir-opt -convert-xegpu-to-xevm -canonicalize %s | FileCheck %s

gpu.module @load_store_check {
    // CHECK-LABEL: gpu.func @load_store(
    gpu.func @load_store(%src: memref<8x16xf32, 1>, %dst: memref<8x16xf32, 1>) kernel {
        // CHECK: %[[W_P_BYTES:.*]] = arith.constant 64 : i32
        // CHECK: %[[ZERO:.*]] = arith.constant 0 : i32
        // CHECK: %[[H:.*]] = arith.constant 8 : i32
        %srcce = memref.memory_space_cast %src : memref<8x16xf32, 1> to memref<8x16xf32>
        %dstte = memref.memory_space_cast %dst : memref<8x16xf32, 1> to memref<8x16xf32>

        %src_tdesc = xegpu.create_nd_tdesc %srcce : memref<8x16xf32> -> !xegpu.tensor_desc<8x16xf32>

        //CHECK: %[[LD_LOADED_I32:.*]] = xevm.blockload2d %{{.*}}, %[[W_P_BYTES]], %[[H]], %[[W_P_BYTES]], %[[ZERO]], %[[ZERO]]
        //CHECK-SAME: <{cache_control = #xevm.load_cache_control<L1c_L2uc_L3c>, elem_size_in_bits = 32 : i32,
        //CHECK-SAME:   pack_register = false, tile_height = 8 : i32, tile_width = 16 : i32, transpose = false,
        //CHECK-SAME:   v_blocks = 1 : i32}> : (!llvm.ptr<1>, i32, i32, i32, i32, i32) -> vector<8xi32>
        %loaded = xegpu.load_nd %src_tdesc[0, 0] <{l1_hint = #xegpu.cache_hint<cached>, l2_hint = #xegpu.cache_hint<uncached>}>
            : !xegpu.tensor_desc<8x16xf32> -> vector<8xf32>

        %tid_x = gpu.thread_id x
        %tid_x_i32 = arith.index_cast %tid_x : index to i32
        %tid_x_f32 = arith.sitofp %tid_x_i32 : i32 to f32
        %loaded_modified = vector.insert %tid_x_f32, %loaded[0] : f32 into vector<8xf32>

        %dst_tdesc = xegpu.create_nd_tdesc %dstte : memref<8x16xf32> -> !xegpu.tensor_desc<8x16xf32, #xegpu.block_tdesc_attr<memory_space = global>>

        //CHECK: xevm.blockstore2d %{{.*}}, %[[W_P_BYTES]], %[[H]], %[[W_P_BYTES]], %[[ZERO]], %[[ZERO]], %{{.*}} <{
        //CHECK-SAME:   cache_control = #xevm.store_cache_control<L1wb_L2uc_L3wb>, elem_size_in_bits = 32 : i32,
        //CHECK-SAME:   tile_height = 8 : i32, tile_width = 16 : i32}> : (!llvm.ptr<1>, i32, i32, i32, i32, i32, vector<8xi32>)
        xegpu.store_nd %loaded_modified, %dst_tdesc[0, 0] <{l1_hint = #xegpu.cache_hint<write_back>, l2_hint = #xegpu.cache_hint<uncached>}>
            : vector<8xf32>, !xegpu.tensor_desc<8x16xf32, #xegpu.block_tdesc_attr<memory_space = global>>
        gpu.return
    }

    // CHECK-LABEL: gpu.func @load_store_with_partial_cache_hints(
    gpu.func @load_store_with_partial_cache_hints(%src: memref<8x16xf32, 1>, %dst: memref<8x16xf32, 1>) kernel {
        // CHECK: %[[W_P_BYTES:.*]] = arith.constant 64 : i32
        // CHECK: %[[ZERO:.*]] = arith.constant 0 : i32
        // CHECK: %[[H:.*]] = arith.constant 8 : i32
        %srcce = memref.memory_space_cast %src : memref<8x16xf32, 1> to memref<8x16xf32>
        %dstte = memref.memory_space_cast %dst : memref<8x16xf32, 1> to memref<8x16xf32>

        %src_tdesc = xegpu.create_nd_tdesc %srcce : memref<8x16xf32> -> !xegpu.tensor_desc<8x16xf32>

        //CHECK: %[[LD_LOADED_I32:.*]] = xevm.blockload2d %{{.*}}, %[[W_P_BYTES]], %[[H]], %[[W_P_BYTES]], %[[ZERO]], %[[ZERO]]
        //CHECK-SAME: <{cache_control = #xevm.load_cache_control<L1c_L2uc_L3c>, elem_size_in_bits = 32 : i32,
        //CHECK-SAME:   pack_register = false, tile_height = 8 : i32, tile_width = 16 : i32, transpose = false,
        //CHECK-SAME:   v_blocks = 1 : i32}> : (!llvm.ptr<1>, i32, i32, i32, i32, i32) -> vector<8xi32>
        %loaded = xegpu.load_nd %src_tdesc[0, 0] <{l1_hint = #xegpu.cache_hint<cached>}>
            : !xegpu.tensor_desc<8x16xf32> -> vector<8xf32>

        %tid_x = gpu.thread_id x
        %tid_x_i32 = arith.index_cast %tid_x : index to i32
        %tid_x_f32 = arith.sitofp %tid_x_i32 : i32 to f32
        %loaded_modified = vector.insert %tid_x_f32, %loaded[0] : f32 into vector<8xf32>

        %dst_tdesc = xegpu.create_nd_tdesc %dstte : memref<8x16xf32> -> !xegpu.tensor_desc<8x16xf32, #xegpu.block_tdesc_attr<memory_space = global>>

        //CHECK: xevm.blockstore2d %{{.*}}, %[[W_P_BYTES]], %[[H]], %[[W_P_BYTES]], %[[ZERO]], %[[ZERO]], %{{.*}} <{
        //CHECK-SAME:   cache_control = #xevm.store_cache_control<Use_Default>, elem_size_in_bits = 32 : i32,
        //CHECK-SAME:   tile_height = 8 : i32, tile_width = 16 : i32}> : (!llvm.ptr<1>, i32, i32, i32, i32, i32, vector<8xi32>)
        xegpu.store_nd %loaded_modified, %dst_tdesc[0, 0] <{}>
            : vector<8xf32>, !xegpu.tensor_desc<8x16xf32, #xegpu.block_tdesc_attr<memory_space = global>>
        gpu.return
    }

    // A 32x16 byte load stays plain unless the caller requests VNNI.
    // CHECK-LABEL: gpu.func @load_nd_8bit(
    gpu.func @load_nd_8bit(%src: memref<32x16xi8, 1>, %dst: memref<32x16xi8, 1>) kernel {
        // CHECK: %[[ZERO:.*]] = arith.constant 0 : i32
        // CHECK: %[[H:.*]] = arith.constant 32 : i32
        // CHECK: %[[W:.*]] = arith.constant 16 : i32
        %srcce = memref.memory_space_cast %src : memref<32x16xi8, 1> to memref<32x16xi8>
        %dstte = memref.memory_space_cast %dst : memref<32x16xi8, 1> to memref<32x16xi8>

        %src_tdesc = xegpu.create_nd_tdesc %srcce : memref<32x16xi8> -> !xegpu.tensor_desc<32x16xi8>

        // CHECK: %[[LOADED:.*]] = xevm.blockload2d %{{.*}}, %[[W]], %[[H]], %[[W]], %[[ZERO]], %[[ZERO]]
        // CHECK-SAME: <{cache_control = #xevm.load_cache_control<L1c_L2uc_L3c>, elem_size_in_bits = 8 : i32,
        // CHECK-SAME:   pack_register = false, tile_height = 32 : i32, tile_width = 16 : i32, transpose = false,
        // CHECK-SAME:   v_blocks = 1 : i32}> : (!llvm.ptr<1>, i32, i32, i32, i32, i32) -> vector<32xi8>
        %loaded = xegpu.load_nd %src_tdesc[0, 0] <{l1_hint = #xegpu.cache_hint<cached>, l2_hint = #xegpu.cache_hint<uncached>}>
            : !xegpu.tensor_desc<32x16xi8> -> vector<32xi8>

        %c0 = arith.constant 0 : index
        vector.store %loaded, %dstte[%c0, %c0] : memref<32x16xi8>, vector<32xi8>

        // CHECK: %[[PACKED:.*]] = xevm.blockload2d
        // CHECK-SAME: elem_size_in_bits = 8 : i32, pack_register = true, tile_height = 32 : i32, tile_width = 16 : i32
        // CHECK-SAME: -> vector<8xi32>
        // CHECK: vector.bitcast %[[PACKED]] : vector<8xi32> to vector<32xi8>
        %packed = xegpu.load_nd %src_tdesc[0, 0] <{packed}> : !xegpu.tensor_desc<32x16xi8> -> vector<32xi8>
        vector.store %packed, %dstte[%c0, %c0] : memref<32x16xi8>, vector<32xi8>
        gpu.return
    }

    // Batched (>2D): the batch offset becomes a row offset; base ptr unchanged.
    // CHECK-LABEL: gpu.func @load_store_batch_dyn(
    // CHECK-SAME:  %[[SRC:.+]]: memref<?x?x?xf32>, %[[DST:.+]]: memref<?x?x?xf32>, %[[Z:.+]]: index
    gpu.func @load_store_batch_dyn(%src: memref<?x?x?xf32>, %dst: memref<?x?x?xf32>,
                                   %z: index) kernel {
        %c0 = arith.constant 0 : index
        // CHECK-DAG: %[[C4I32:.+]] = arith.constant 4 : i32
        // CHECK-DAG: %[[C1I32:.+]] = arith.constant 1 : i32

        // In-plane offset is 0, so canonicalize folds the add away.
        // base_height is the row extent size[1] + (size[0] - 1) * batch_rows.
        // CHECK: %{{.+}}, %{{.+}}, %[[LSZ:.+]]:3, %[[LSTR:.+]]:3 = memref.extract_strided_metadata %[[SRC]]
        // CHECK: %[[LPITCH:.+]] = arith.index_cast %[[LSTR]]#1 : index to i32
        // CHECK: %[[LSTRIDE:.+]] = arith.index_cast %[[LSTR]]#0 : index to i32
        // CHECK: %[[LROWS:.+]] = arith.divui %[[LSTRIDE]], %[[LPITCH]] : i32
        // CHECK: %[[LH:.+]] = arith.index_cast %[[LSZ]]#1 : index to i32
        // CHECK: %[[LBATCH:.+]] = arith.index_cast %[[LSZ]]#0 : index to i32
        // CHECK: %[[LBATCHM1:.+]] = arith.subi %[[LBATCH]], %[[C1I32]] : i32
        // CHECK: %[[LBATCH_ROWS:.+]] = arith.muli %[[LBATCHM1]], %[[LROWS]] : i32
        // CHECK: %[[LFLAT_H:.+]] = arith.addi %[[LH]], %[[LBATCH_ROWS]] : i32
        // CHECK: %[[LBASE:.+]] = vector.extract %{{.+}}[0] : i64 from vector<4xi64>
        // CHECK: %[[LZ:.+]] = arith.index_cast %[[Z]] : index to i32
        // CHECK: %[[LY:.+]] = arith.muli %[[LZ]], %[[LROWS]] : i32
        // CHECK: %[[LPTR:.+]] = llvm.inttoptr %[[LBASE]] : i64 to !llvm.ptr<1>
        // CHECK: xevm.blockload2d %[[LPTR]], %{{.+}}, %[[LFLAT_H]], %{{.+}}, %{{.+}}, %[[LY]]{{.*}}tile_height = 8 : i32, tile_width = 16 : i32
        %st = xegpu.create_nd_tdesc %src : memref<?x?x?xf32> -> !xegpu.tensor_desc<1x8x16xf32>
        %v = xegpu.load_nd %st[%z, %c0, %c0] : !xegpu.tensor_desc<1x8x16xf32> -> vector<8xf32>

        // Store: same handling.
        // CHECK: %{{.+}}, %{{.+}}, %[[SSZ:.+]]:3, %[[SSTR:.+]]:3 = memref.extract_strided_metadata %[[DST]]
        // CHECK: %[[SPITCH:.+]] = arith.index_cast %[[SSTR]]#1 : index to i32
        // CHECK: %[[SSTRIDE:.+]] = arith.index_cast %[[SSTR]]#0 : index to i32
        // CHECK: %[[SROWS:.+]] = arith.divui %[[SSTRIDE]], %[[SPITCH]] : i32
        // CHECK: %[[SH:.+]] = arith.index_cast %[[SSZ]]#1 : index to i32
        // CHECK: %[[SBATCH:.+]] = arith.index_cast %[[SSZ]]#0 : index to i32
        // CHECK: %[[SBATCHM1:.+]] = arith.subi %[[SBATCH]], %[[C1I32]] : i32
        // CHECK: %[[SBATCH_ROWS:.+]] = arith.muli %[[SBATCHM1]], %[[SROWS]] : i32
        // CHECK: %[[SFLAT_H:.+]] = arith.addi %[[SH]], %[[SBATCH_ROWS]] : i32
        // CHECK: %[[SBASE:.+]] = vector.extract %{{.+}}[0] : i64 from vector<4xi64>
        // CHECK: %[[SZ:.+]] = arith.index_cast %[[Z]] : index to i32
        // CHECK: %[[SY:.+]] = arith.muli %[[SZ]], %[[SROWS]] : i32
        // CHECK: %[[SPTR:.+]] = llvm.inttoptr %[[SBASE]] : i64 to !llvm.ptr<1>
        // CHECK: xevm.blockstore2d %[[SPTR]], %{{.+}}, %[[SFLAT_H]], %{{.+}}, %{{.+}}, %[[SY]]{{.*}}tile_height = 8 : i32, tile_width = 16 : i32
        %dt = xegpu.create_nd_tdesc %dst : memref<?x?x?xf32> -> !xegpu.tensor_desc<1x8x16xf32>
        xegpu.store_nd %v, %dt[%z, %c0, %c0] : vector<8xf32>, !xegpu.tensor_desc<1x8x16xf32>
        gpu.return
    }
}
