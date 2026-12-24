// RUN: mlir-opt --xegpu-blocking -split-input-file %s | FileCheck %s

#a = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [8, 1]>
#b = #xegpu.layout<inst_data = [16, 16], lane_layout = [1, 16], lane_data = [16, 1]>
#c = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [8, 1]>
gpu.module @test_kernel {
  gpu.func @gemm_with_one_to_n_lowering(%A: memref<1024x1024xf16>, %B: memref<1024x1024xf16>, %C: memref<1024x1024xf32>) {
    %c0 = arith.constant 0 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %c1024 = arith.constant 1024 : index
    %block_id_x = gpu.block_id x
    %block_id_y = gpu.block_id y
    %m = arith.muli %block_id_x, %c16 : index
    %n = arith.muli %block_id_y, %c32 : index

    %c_tdesc = xegpu.create_nd_tdesc %C : memref<1024x1024xf32> -> !xegpu.tensor_desc<16x32xf32, #c>
    %c_init = xegpu.load_nd %c_tdesc[0, 0] <{layout = #c}>: !xegpu.tensor_desc<16x32xf32, #c> -> vector<16x32xf32>

    %a_tdesc = xegpu.create_nd_tdesc %A : memref<1024x1024xf16> -> !xegpu.tensor_desc<16x32xf16, #a>
    %b_tdesc = xegpu.create_nd_tdesc %B : memref<1024x1024xf16> -> !xegpu.tensor_desc<32x32xf16, #b>
    %out = scf.for %k = %c0 to %c1024 step %c32
      iter_args(%arg2 = %c_init)
      -> (vector<16x32xf32>) {
      //CHECK-COUNT-4: xegpu.load_nd {{.*}} -> vector<8x16xf16>
      %a = xegpu.load_nd %a_tdesc[%c0, %k] <{layout = #a}>: !xegpu.tensor_desc<16x32xf16, #a> -> vector<16x32xf16>
      //CHECK-COUNT-4: xegpu.load_nd {{.*}} -> vector<16x16xf16>
      %b = xegpu.load_nd %b_tdesc[%k, %c0] <{layout = #b}>: !xegpu.tensor_desc<32x32xf16, #b> -> vector<32x32xf16>
      //CHECK-COUNT-8: xegpu.dpas {{.*}} <{layout_a = #xegpu.layout<lane_layout =
      %c = xegpu.dpas %a, %b, %arg2 <{layout_a = #a, layout_b = #b, layout_cd = #c}>: vector<16x32xf16>, vector<32x32xf16>, vector<16x32xf32> -> vector<16x32xf32>
      scf.yield %c
        : vector<16x32xf32>
    }
    //CHECK-COUNT-4: xegpu.store_nd {{.*}} : vector<8x16xf32>, !xegpu.tensor_desc<8x16xf32, #xegpu.layout<lane_layout = [1, 16], lane_data = [8, 1]>>
    xegpu.store_nd %out, %c_tdesc[0, 0] <{layout = #c}>: vector<16x32xf32>, !xegpu.tensor_desc<16x32xf32, #c>
    gpu.return
  }
}

// -----
#l1 = #xegpu.layout<inst_data = [8, 16]>
#l2 = #xegpu.layout<inst_data = [16, 16]>
gpu.module @test_kernel {
  gpu.func @gemm_with_inst_data_only_attribute(%A: memref<1024x1024xf16>, %B: memref<1024x1024xf16>, %C: memref<1024x1024xf32>) {
    %c0 = arith.constant 0 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %c1024 = arith.constant 1024 : index
    %block_id_x = gpu.block_id x
    %block_id_y = gpu.block_id y
    %m = arith.muli %block_id_x, %c16 : index
    %n = arith.muli %block_id_y, %c32 : index

    %c_tdesc = xegpu.create_nd_tdesc %C : memref<1024x1024xf32> -> !xegpu.tensor_desc<16x32xf32, #l1>
    %c_init = xegpu.load_nd %c_tdesc[0, 0] <{layout = #l1}>: !xegpu.tensor_desc<16x32xf32, #l1> -> vector<16x32xf32>

    %a_tdesc = xegpu.create_nd_tdesc %A : memref<1024x1024xf16> -> !xegpu.tensor_desc<16x32xf16, #l1>
    %b_tdesc = xegpu.create_nd_tdesc %B : memref<1024x1024xf16> -> !xegpu.tensor_desc<32x32xf16, #l2>
    %out = scf.for %k = %c0 to %c1024 step %c32
      iter_args(%arg2 = %c_init)
      -> (vector<16x32xf32>) {
      //CHECK-COUNT-4: xegpu.load_nd {{.*}} -> vector<8x16xf16>
      %a = xegpu.load_nd %a_tdesc[%c0, %k] <{layout = #l1}>: !xegpu.tensor_desc<16x32xf16, #l1> -> vector<16x32xf16>
      //CHECK-COUNT-4: xegpu.load_nd {{.*}} -> vector<16x16xf16>
      %b = xegpu.load_nd %b_tdesc[%k, %c0] <{layout = #l2}>: !xegpu.tensor_desc<32x32xf16, #l2> -> vector<32x32xf16>
      //CHECK-COUNT-8: xegpu.dpas {{[^<]*}} :
      %c = xegpu.dpas %a, %b, %arg2 <{layout_a = #l1, layout_b = #l2, layout_cd = #l1}>: vector<16x32xf16>, vector<32x32xf16>, vector<16x32xf32> -> vector<16x32xf32>
      scf.yield %c
        : vector<16x32xf32>
    }
    //CHECK-COUNT-4: xegpu.store_nd {{.*}} : vector<8x16xf32>, !xegpu.tensor_desc<8x16xf32>
    xegpu.store_nd %out, %c_tdesc[0, 0] <{layout = #l1}>: vector<16x32xf32>, !xegpu.tensor_desc<16x32xf32, #l1>
    gpu.return
  }
}

// -----
#l1 = #xegpu.layout<inst_data = [8, 16]>
#l2 = #xegpu.layout<inst_data = [16, 16]>
gpu.module @test_kernel {
  gpu.func @gemm_with_one_to_one_lowering(%A: memref<1024x1024xf16>, %B: memref<1024x1024xf16>, %C: memref<1024x1024xf32>) {
    %c0 = arith.constant 0 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %c1024 = arith.constant 1024 : index
    %block_id_x = gpu.block_id x
    %block_id_y = gpu.block_id y
    %m = arith.muli %block_id_x, %c8 : index
    %n = arith.muli %block_id_y, %c32 : index

    %c_tdesc = xegpu.create_nd_tdesc %C : memref<1024x1024xf32> -> !xegpu.tensor_desc<8x32xf32, #l1>

    //CHECK-COUNT-2: xegpu.load_nd {{.*}} : !xegpu.tensor_desc<8x16xf32> -> vector<8x16xf32>
    %c_init = xegpu.load_nd %c_tdesc[0, 0] <{layout = #l1}>: !xegpu.tensor_desc<8x32xf32, #l1> -> vector<8x32xf32>

    %c2 = arith.constant 2 : index
    %a_tdesc = xegpu.create_nd_tdesc %A : memref<1024x1024xf16> -> !xegpu.tensor_desc<8x16xf16, #l1>
    %b_tdesc = xegpu.create_nd_tdesc %B : memref<1024x1024xf16> -> !xegpu.tensor_desc<16x32xf16, #l2>
    %out = scf.for %k = %c0 to %c1024 step %c16
      iter_args(%arg2 = %c_init)
      -> (vector<8x32xf32>) {
      %a_off = arith.muli %k, %c2 : index
      //CHECK: xegpu.load_nd {{.*}} : !xegpu.tensor_desc<8x16xf16> -> vector<8x16xf16>
      %a = xegpu.load_nd %a_tdesc[%c0, %a_off] <{layout = #l1}>: !xegpu.tensor_desc<8x16xf16, #l1> -> vector<8x16xf16>
      //CHECK-COUNT-2: xegpu.load_nd {{.*}} : !xegpu.tensor_desc<16x16xf16> -> vector<16x16xf16>
      %b = xegpu.load_nd %b_tdesc[%a_off, %c0] <{layout = #l2}>: !xegpu.tensor_desc<16x32xf16, #l2> -> vector<16x32xf16>
      %c = xegpu.dpas %a, %b, %arg2 <{layout_a = #l1, layout_b = #l2, layout_cd = #l1}>: vector<8x16xf16>, vector<16x32xf16>, vector<8x32xf32> -> vector<8x32xf32>
      scf.yield %c
        : vector<8x32xf32>
    }
    //CHECK-COUNT-2: xegpu.store_nd {{.*}} : vector<8x16xf32>, !xegpu.tensor_desc<8x16xf32>
    xegpu.store_nd %out, %c_tdesc[0, 0] <{layout = #l1}>: vector<8x32xf32>, !xegpu.tensor_desc<8x32xf32, #l1>
    gpu.return
  }
}

// -----
#a = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [8, 1]>
#b = #xegpu.layout<inst_data = [16, 16], lane_layout = [1, 16], lane_data = [16, 1]>
#c = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [8, 1]>
gpu.module @test_kernel {
  gpu.func @gemm_with_elemwise_preop(%A: memref<1024x1024xf16>, %B: memref<1024x1024xf16>, %C: memref<1024x1024xf32>) {
    %c0 = arith.constant 0 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %c1024 = arith.constant 1024 : index
    %block_id_x = gpu.block_id x
    %block_id_y = gpu.block_id y
    %m = arith.muli %block_id_x, %c16 : index
    %n = arith.muli %block_id_y, %c32 : index

    %c_tdesc = xegpu.create_nd_tdesc %C : memref<1024x1024xf32> -> !xegpu.tensor_desc<16x32xf32, #c>
    %c_init = xegpu.load_nd %c_tdesc[0, 0] <{layout = #c}>: !xegpu.tensor_desc<16x32xf32, #c> -> vector<16x32xf32>

    %a_tdesc = xegpu.create_nd_tdesc %A : memref<1024x1024xf16> -> !xegpu.tensor_desc<16x32xf16, #a>
    %b_tdesc = xegpu.create_nd_tdesc %B : memref<1024x1024xf16> -> !xegpu.tensor_desc<32x32xf16, #b>
    %out = scf.for %k = %c0 to %c1024 step %c32
      iter_args(%arg2 = %c_init)
      -> (vector<16x32xf32>) {
      //CHECK-COUNT-4: xegpu.load_nd {{.*}} -> vector<8x16xf16>
      %a = xegpu.load_nd %a_tdesc[%c0, %k] <{layout = #a}>: !xegpu.tensor_desc<16x32xf16, #a> -> vector<16x32xf16>
      //CHECK-COUNT-4: xegpu.load_nd {{.*}} -> vector<16x16xf16>
      %b = xegpu.load_nd %b_tdesc[%k, %c0] <{layout = #b}>: !xegpu.tensor_desc<32x32xf16, #b> -> vector<32x32xf16>
      //CHECK-COUNT-4: math.exp {{.*}} : vector<8x16xf16>
      %e = math.exp %a : vector<16x32xf16>
      //CHECK-COUNT-8: xegpu.dpas {{.*}} <{layout_a = #xegpu.layout<lane_layout =
      %c = xegpu.dpas %e, %b, %arg2 <{layout_a = #a, layout_b = #b, layout_cd = #c}>: vector<16x32xf16>, vector<32x32xf16>, vector<16x32xf32> -> vector<16x32xf32>
      scf.yield %c
        : vector<16x32xf32>
    }
    //CHECK-COUNT-4: xegpu.store_nd {{.*}} : vector<8x16xf32>, !xegpu.tensor_desc<8x16xf32, #xegpu.layout<lane_layout = [1, 16], lane_data = [8, 1]>>
    xegpu.store_nd %out, %c_tdesc[0, 0] <{layout = #c}>: vector<16x32xf32>, !xegpu.tensor_desc<16x32xf32, #c>
    gpu.return
  }
}

// -----
#l = #xegpu.layout<inst_data = [8, 16]>
gpu.module @test_kernel {
  gpu.func @elementwise_with_inst_data_only(%A: memref<1024x1024xf16>, %B: memref<1024x1024xf16>, %C: memref<1024x1024xf16>) {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %c1024 = arith.constant 1024 : index
    %block_id_x = gpu.block_id x
    %block_id_y = gpu.block_id y
    %m = arith.muli %block_id_x, %c32 : index

    %a_tdesc = xegpu.create_nd_tdesc %A : memref<1024x1024xf16> -> !xegpu.tensor_desc<16x32xf16, #l>
    %b_tdesc = xegpu.create_nd_tdesc %B : memref<1024x1024xf16> -> !xegpu.tensor_desc<16x32xf16, #l>
    %c_tdesc = xegpu.create_nd_tdesc %C : memref<1024x1024xf16> -> !xegpu.tensor_desc<16x32xf16, #l>

    scf.for %k = %c0 to %c1024 step %c32 {
      //CHECK-COUNT-8: xegpu.load_nd {{.*}}  : !xegpu.tensor_desc<8x16xf16> -> vector<8x16xf16>
      %a = xegpu.load_nd %a_tdesc[%c0, %k] <{layout = #l}>: !xegpu.tensor_desc<16x32xf16, #l> -> vector<16x32xf16>
      %b = xegpu.load_nd %b_tdesc[%c0, %k] <{layout = #l}>: !xegpu.tensor_desc<16x32xf16, #l> -> vector<16x32xf16>

      //CHECK-COUNT-4: arith.addf {{.*}} : vector<8x16xf16>
      %c = arith.addf %a, %b : vector<16x32xf16>

      //CHECK-COUNT-4: xegpu.store_nd {{.*}} : vector<8x16xf16>, !xegpu.tensor_desc<8x16xf16>
      xegpu.store_nd %c, %c_tdesc[%c0, %k] <{layout = #l}>: vector<16x32xf16>, !xegpu.tensor_desc<16x32xf16, #l>
    }
    gpu.return
  }
}

// -----
#l = #xegpu.layout<inst_data = [8]>
gpu.module @test_kernel {
  gpu.func @elementwise_1D(%A: memref<1024x1024xf16>, %B: memref<1024x1024xf16>, %C: memref<1024x1024xf16>) {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %c1024 = arith.constant 1024 : index
    %block_id_x = gpu.block_id x
    %block_id_y = gpu.block_id y
    %m = arith.muli %block_id_x, %c32 : index

    %a_tdesc = xegpu.create_nd_tdesc %A : memref<1024x1024xf16> -> !xegpu.tensor_desc<32xf16, #l>
    %b_tdesc = xegpu.create_nd_tdesc %B : memref<1024x1024xf16> -> !xegpu.tensor_desc<32xf16, #l>
    %c_tdesc = xegpu.create_nd_tdesc %C : memref<1024x1024xf16> -> !xegpu.tensor_desc<32xf16, #l>

    scf.for %k = %c0 to %c1024 step %c32 {
      //CHECK-COUNT-8: xegpu.load_nd {{.*}}  : !xegpu.tensor_desc<8xf16> -> vector<8xf16>
      %a = xegpu.load_nd %a_tdesc[%k] <{layout = #l}>: !xegpu.tensor_desc<32xf16, #l> -> vector<32xf16>
      %b = xegpu.load_nd %b_tdesc[%k] <{layout = #l}>: !xegpu.tensor_desc<32xf16, #l> -> vector<32xf16>

      //CHECK-COUNT-4: arith.addf {{.*}} : vector<8xf16>
      %c = arith.addf %a, %b : vector<32xf16>

      //CHECK-COUNT-4: xegpu.store_nd {{.*}} : vector<8xf16>, !xegpu.tensor_desc<8xf16>
      xegpu.store_nd %c, %c_tdesc[%k] <{layout = #l}>: vector<32xf16>, !xegpu.tensor_desc<32xf16, #l>
    }
    gpu.return
  }
}

// -----
#l = #xegpu.layout<inst_data = [16, 16]>
#r = #xegpu.slice<#xegpu.layout<inst_data = [16, 16]>, dims = [0]>
gpu.module @test_kernel  {
  gpu.func @reduce_dim_0(%a: memref<16x512xf32>, %b: memref<512xf32>)  kernel attributes {VectorComputeFunctionINTEL, spirv.entry_point_abi = #spirv.entry_point_abi<>} {
    %acc = arith.constant dense<0.0> : vector<64xf32>
    %c64 = arith.constant 64 : index
    %block_id_x = gpu.block_id x
    %m = arith.muli %block_id_x, %c64 : index
    %0 = xegpu.create_nd_tdesc %a : memref<16x512xf32> -> !xegpu.tensor_desc<16x64xf32, #l>
    %1 = xegpu.load_nd %0[0, 0] <{layout = #l}>: !xegpu.tensor_desc<16x64xf32, #l> -> vector<16x64xf32>
    // CHECK: vector.multi_reduction <add>, {{.*}}, [[ACC:%[0-9A-Za-z]+]] [0] : vector<16x16xf32> to vector<16xf32>
    // CHECK-COUNT-3: vector.multi_reduction <add>, {{.*}}, [[ACC]] [0] : vector<16x16xf32> to vector<16xf32>
    %2 = vector.multi_reduction <add>, %1, %acc [0]: vector<16x64xf32> to vector<64xf32>
    %3 = xegpu.create_nd_tdesc %b : memref<512xf32> -> !xegpu.tensor_desc<64xf32, #r>
    xegpu.store_nd %2, %3[0] <{layout = #r}>: vector<64xf32>, !xegpu.tensor_desc<64xf32, #r>
    gpu.return
  }
}

// -----
#l = #xegpu.layout<inst_data = [16, 16]>
#r = #xegpu.slice<#xegpu.layout<inst_data = [16, 16]>, dims = [1]>
gpu.module @test_kernel   {
  gpu.func @reduce_dim_1(%a: memref<512x32xf32>, %b: memref<512xf32>)  kernel attributes {VectorComputeFunctionINTEL, spirv.entry_point_abi = #spirv.entry_point_abi<>} {
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    %acc = arith.constant dense<0.0> : vector<32xf32>

    %block_id_x = gpu.block_id x
    %block_id_y = gpu.block_id y

    %m = arith.muli %block_id_x, %c32 : index
    %n = arith.muli %block_id_y, %c32 : index
    %0 = xegpu.create_nd_tdesc %a : memref<512x32xf32> -> !xegpu.tensor_desc<32x128xf32, #l>
    %1 = xegpu.load_nd %0[0, 0] <{layout = #l}>: !xegpu.tensor_desc<32x128xf32, #l> -> vector<32x128xf32>

    // CHECK-COUNT-7: arith.addf {{.*}} : vector<16x16xf32>
    // CHECK: vector.multi_reduction <add>, {{.*}} [1] : vector<16x16xf32> to vector<16xf32>
    // CHECK-COUNT-7: arith.addf {{.*}} : vector<16x16xf32>
    // CHECK: vector.multi_reduction <add>, {{.*}} [1] : vector<16x16xf32> to vector<16xf32>

    %2 = vector.multi_reduction <add>, %1, %acc [1]: vector<32x128xf32> to vector<32xf32>
    %3 = xegpu.create_nd_tdesc %b : memref<512xf32> -> !xegpu.tensor_desc<32xf32, #r>
    xegpu.store_nd %2, %3[0] <{layout = #r}>: vector<32xf32>, !xegpu.tensor_desc<32xf32, #r>
    gpu.return
  }
}

// -----
#r = #xegpu.layout<inst_data = [16]>
#l = #xegpu.layout<inst_data = [16, 16]>
gpu.module @test_kernel   {
  gpu.func @broadcast_dim_0(%a: memref<512xf32>, %b: memref<16x512xf32>)  kernel attributes {VectorComputeFunctionINTEL, spirv.entry_point_abi = #spirv.entry_point_abi<>} {

    %c64 = arith.constant 64 : index
    %block_id_x = gpu.block_id x
    %m = arith.muli %block_id_x, %c64 : index
    %0 = xegpu.create_nd_tdesc %a : memref<512xf32> -> !xegpu.tensor_desc<64xf32, #r>
    %1 = xegpu.load_nd %0[0] <{layout = #r}>: !xegpu.tensor_desc<64xf32, #r> -> vector<64xf32>
    // CHECK-COUNT-4: vector.broadcast {{.*}} : vector<16xf32> to vector<16x16xf32>
    %2 = vector.broadcast  %1 : vector<64xf32> to vector<16x64xf32>
    %3 = xegpu.create_nd_tdesc %b : memref<16x512xf32> -> !xegpu.tensor_desc<16x64xf32, #l>
    xegpu.store_nd %2, %3[0, 0] <{layout = #l}>: vector<16x64xf32>, !xegpu.tensor_desc<16x64xf32, #l>
    gpu.return
  }
}

// -----
#r = #xegpu.layout<inst_data = [16]>
#l = #xegpu.layout<inst_data = [16, 16]>
gpu.module @test_kernel  {
  gpu.func @broadcast_dim_1(%a: memref<512xf32>, %b: memref<16x512xf32>)  kernel attributes {VectorComputeFunctionINTEL, spirv.entry_point_abi = #spirv.entry_point_abi<>} {

    %c32 = arith.constant 32 : index
    %block_id_x = gpu.block_id x
    %m = arith.muli %block_id_x, %c32 : index
    %0 = xegpu.create_nd_tdesc %a : memref<512xf32> -> !xegpu.tensor_desc<32xf32, #r>
    %1 = xegpu.load_nd %0[0] <{layout = #r}>: !xegpu.tensor_desc<32xf32, #r> -> vector<32xf32>
    %11 = vector.shape_cast %1 :  vector<32xf32> to vector<32x1xf32>
    // CHECK-COUNT-8: vector.broadcast {{.*}}: vector<16x1xf32> to vector<16x16xf32>
    %2 = vector.broadcast  %11 : vector<32x1xf32> to vector<32x64xf32>
    %3 = xegpu.create_nd_tdesc %b : memref<16x512xf32> -> !xegpu.tensor_desc<32x64xf32, #l>
    xegpu.store_nd %2, %3[0, 0] <{layout = #l}> : vector<32x64xf32>, !xegpu.tensor_desc<32x64xf32, #l>
    gpu.return
  }
}

// -----
#l = #xegpu.layout<inst_data = [16, 8]>
#t = #xegpu.layout<inst_data = [8, 16]>
gpu.module @test_kernel   {
  gpu.func @transpose(%a: memref<512x8xf32>, %b: memref<8x512xf32>)  kernel attributes {VectorComputeFunctionINTEL, spirv.entry_point_abi = #spirv.entry_point_abi<>} {

    %c32 = arith.constant 32 : index
    %block_id_x = gpu.block_id x
    %m = arith.muli %block_id_x, %c32 : index
    %0 = xegpu.create_nd_tdesc %a : memref<512x8xf32> -> !xegpu.tensor_desc<32x8xf32, #l>
    %1 = xegpu.load_nd %0[0, 0] <{layout = #l}>: !xegpu.tensor_desc<32x8xf32, #l> -> vector<32x8xf32>
    // CHECK-COUNT-2: vector.transpose {{.*}}  [1, 0] : vector<16x8xf32> to vector<8x16xf32>
    %2 = vector.transpose  %1, [1, 0] : vector<32x8xf32> to vector<8x32xf32>
    %3 = xegpu.create_nd_tdesc %b : memref<8x512xf32> -> !xegpu.tensor_desc<8x32xf32, #t>
    xegpu.store_nd %2, %3[0, 0] <{layout = #t}>: vector<8x32xf32>, !xegpu.tensor_desc<8x32xf32, #t>
    gpu.return
  }
}

// -----
#l = #xegpu.layout<inst_data = [16]>
gpu.module @test_kernel {
  gpu.func @test_vector_constant_mask(%src: ui64, %dst: ui64) {
    //CHECK: arith.constant dense<true> : vector<16xi1>
    %mask = vector.constant_mask [32] : vector<32xi1>
    %cst = arith.constant dense<[
      0,   8,  16,  24,  32,  40,  48,  56,
      64,  72,  80,  88,  96, 104, 112, 120,
      128, 136, 144, 152, 160, 168, 176, 184,
      192, 200, 208, 216, 224, 232, 240, 248
    ]> : vector<32xindex>
    %ld = xegpu.load %src[%cst], %mask <{layout = #l, l1_hint = #xegpu.cache_hint<cached>}> : ui64, vector<32xindex>, vector<32xi1> -> vector<32xf32>
    xegpu.store %ld, %dst[%cst], %mask <{layout = #l, l1_hint = #xegpu.cache_hint<cached>}> : vector<32xf32>, ui64, vector<32xindex>, vector<32xi1>
    gpu.return
  }
}

// -----
#l = #xegpu.layout<inst_data = [16]>
gpu.module @test_kernel {
  gpu.func @test_vector_create_mask(%src: ui64, %dst: ui64) {
    %c16 = arith.constant 16 : index
    //CHECK-COUNT-2: vector.create_mask {{.*}} : vector<16xi1>
    %mask = vector.create_mask %c16 : vector<32xi1>
    %cst = arith.constant dense<[
      0,   8,  16,  24,  32,  40,  48,  56,
      64,  72,  80,  88,  96, 104, 112, 120,
      128, 136, 144, 152, 160, 168, 176, 184,
      192, 200, 208, 216, 224, 232, 240, 248
    ]> : vector<32xindex>
    %ld = xegpu.load %src[%cst], %mask <{layout = #l, l1_hint = #xegpu.cache_hint<cached>}> : ui64, vector<32xindex>, vector<32xi1> -> vector<32xf32>
    xegpu.store %ld, %dst[%cst], %mask <{layout = #l, l1_hint = #xegpu.cache_hint<cached>}> : vector<32xf32>, ui64, vector<32xindex>, vector<32xi1>
    gpu.return
  }
}

// -----
#l = #xegpu.layout<inst_data = [16]>
gpu.module @test_kernel {
  gpu.func @test_vector_step(%src: ui64, %dst: ui64) {
    %c16 = arith.constant 16 : index
    //CHECK: [[cst:%.+]] = arith.constant dense<16> : vector<16xindex>
    //CHECK: [[step:%.+]] = vector.step : vector<16xindex>
    //CHECK: arith.addi [[step]], [[cst]] : vector<16xindex>
    %step = vector.step : vector<32xindex>
    %mask = vector.create_mask %c16 : vector<32xi1>
    %ld = xegpu.load %src[%step], %mask <{layout = #l, l1_hint = #xegpu.cache_hint<cached>}> : ui64, vector<32xindex>, vector<32xi1> -> vector<32xf32>
    xegpu.store %ld, %dst[%step], %mask <{layout = #l, l1_hint = #xegpu.cache_hint<cached>}> : vector<32xf32>, ui64, vector<32xindex>, vector<32xi1>
    gpu.return
  }
}

// -----
#a = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [8, 1]>
#b = #xegpu.layout<inst_data = [16, 16], lane_layout = [1, 16], lane_data = [16, 1]>
#c = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [8, 1]>

gpu.module @test_kernel {
  //CHECK-LABEL: gpu.func @convert_layout
  //CHECK-SAME: [[arg0:%.+]]: memref<16x16xf16>, [[arg1:%.+]]: memref<16x16xf16>, [[arg2:%.+]]: memref<16x16xf32>
  //CHECK: [[c8:%.+]] = arith.constant 8 : index
  //CHECK: [[c0:%.+]] = arith.constant 0 : index
  //CHECK: [[a:%.+]] = xegpu.create_nd_tdesc [[arg0]] : memref<16x16xf16> -> !xegpu.tensor_desc<16x16xf16, #xegpu.layout<lane_layout = [1, 16], lane_data = [16, 1]>>
  //CHECK: [[b:%.+]] = xegpu.create_nd_tdesc [[arg1]] : memref<16x16xf16> -> !xegpu.tensor_desc<16x16xf16, #xegpu.layout<lane_layout = [1, 16], lane_data = [16, 1]>>
  //CHECK: [[load_a:%.+]] = xegpu.load_nd [[a]][[[c0]], [[c0]]] <{layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [16, 1]>}> : !xegpu.tensor_desc<16x16xf16, #xegpu.layout<lane_layout = [1, 16], lane_data = [16, 1]>> -> vector<16x16xf16>
  //CHECK: [[load_b:%.+]] = xegpu.load_nd [[b]][[[c0]], [[c0]]] <{layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [16, 1]>}> : !xegpu.tensor_desc<16x16xf16, #xegpu.layout<lane_layout = [1, 16], lane_data = [16, 1]>> -> vector<16x16xf16>
  //CHECK: [[cvt:%.+]] = xegpu.convert_layout [[load_a]] <{input_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [16, 1]>, target_layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [8, 1]>}> : vector<16x16xf16>
  //CHECK: [[a0:%.+]] = vector.extract_strided_slice [[cvt]] offsets = [0, 0], sizes = [8, 16], strides = [1, 1] : vector<16x16xf16> to vector<8x16xf16>
  //CHECK: [[a1:%.+]] = vector.extract_strided_slice [[cvt]] offsets = [8, 0], sizes = [8, 16], strides = [1, 1] : vector<16x16xf16> to vector<8x16xf16>
  //CHECK: [[dpas0:%.+]] = xegpu.dpas [[a0]], [[load_b]]
  //CHECK: [[dpas1:%.+]] = xegpu.dpas [[a1]], [[load_b]]
  //CHECK: [[c_tdesc:%.+]] = xegpu.create_nd_tdesc [[arg2]] : memref<16x16xf32> -> !xegpu.tensor_desc<8x16xf32, #xegpu.layout<lane_layout = [1, 16], lane_data = [8, 1]>>
  //CHECK: xegpu.store_nd [[dpas0]], [[c_tdesc]][[[c0]], [[c0]]] <{layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [8, 1]>}> : vector<8x16xf32>, !xegpu.tensor_desc<8x16xf32, #xegpu.layout<lane_layout = [1, 16], lane_data = [8, 1]>>
  //CHECK: xegpu.store_nd [[dpas1]], [[c_tdesc]][[[c8]], [[c0]]] <{layout = #xegpu.layout<lane_layout = [1, 16], lane_data = [8, 1]>}> : vector<8x16xf32>, !xegpu.tensor_desc<8x16xf32, #xegpu.layout<lane_layout = [1, 16], lane_data = [8, 1]>>

  gpu.func @convert_layout(%A: memref<16x16xf16>, %B: memref<16x16xf16>, %C: memref<16x16xf32>) {
    %c0 = arith.constant 0 : index
    %a_tdesc = xegpu.create_nd_tdesc %A : memref<16x16xf16> -> !xegpu.tensor_desc<16x16xf16, #b>
    %b_tdesc = xegpu.create_nd_tdesc %B : memref<16x16xf16> -> !xegpu.tensor_desc<16x16xf16, #b>
    %a = xegpu.load_nd %a_tdesc[0, 0] <{layout = #b}>: !xegpu.tensor_desc<16x16xf16, #b> -> vector<16x16xf16>
    %b = xegpu.load_nd %b_tdesc[0, 0] <{layout = #b}>: !xegpu.tensor_desc<16x16xf16, #b> -> vector<16x16xf16>
    %a1 = xegpu.convert_layout %a <{input_layout = #b, target_layout = #a}> : vector<16x16xf16>
    %c = xegpu.dpas %a1, %b <{layout_a = #a, layout_b = #b, layout_cd = #c}>: vector<16x16xf16>, vector<16x16xf16> -> vector<16x16xf32>
    %c_tdesc = xegpu.create_nd_tdesc %C : memref<16x16xf32> -> !xegpu.tensor_desc<16x16xf32, #c>
    xegpu.store_nd %c, %c_tdesc[0, 0] <{layout = #c}>: vector<16x16xf32>, !xegpu.tensor_desc<16x16xf32, #c>
    gpu.return
  }
}

// -----

#a = #xegpu.layout<inst_data = [8, 16]>
gpu.module @test_kernel {
  //CHECK-LABEL: gpu.func @convert_layout_scalar
  // CHECK-NOT: xegpu.convert_layout
  gpu.func @convert_layout_scalar(%arg0: memref<16x16xf16>, %arg1: memref<4xf16>) {
    %acc = arith.constant 0.000000e+00 : f16
    %c0 = arith.constant 0 : index
    %a_tdesc = xegpu.create_nd_tdesc %arg0 : memref<16x16xf16> -> !xegpu.tensor_desc<16x16xf16, #a>
    %a = xegpu.load_nd %a_tdesc[0, 0] <{layout = #a}>: !xegpu.tensor_desc<16x16xf16, #a> -> vector<16x16xf16>
    %a_reduce = vector.multi_reduction <add>, %a, %acc [0, 1] : vector<16x16xf16> to f16
    %13 = xegpu.convert_layout %a_reduce <{target_layout = #xegpu.slice<#a, dims = [0, 1]>}> : f16
    memref.store %13, %arg1[%c0] : memref<4xf16>
    gpu.return
  }
}

// -----

#in = #xegpu.slice<#xegpu.layout<inst_data = [1, 16]>, dims = [1]>
#out = #xegpu.slice<#xegpu.layout<inst_data = [1, 16], lane_layout = [1, 16], lane_data = [1, 1]>, dims = [1]>
gpu.module @test_kernel {
  // CHECK-LABEL: gpu.func @convert_layout_drop_inst_data_to_null
  // CHECK-NOT: xegpu.convert_layout
  gpu.func @convert_layout_drop_inst_data_to_null(%arg0: vector<2xf32>) -> vector<2xf32> {
    %0 = xegpu.convert_layout %arg0 <{input_layout = #in, target_layout = #out}> : vector<2xf32>
    gpu.return %0 : vector<2xf32>
  }
}

// -----

gpu.module @test_kernel {
  // CHECK-LABEL: gpu.func @convert_layout_drop_slice_inst_data_to_null
  // CHECK-NOT: xegpu.convert_layout
  gpu.func @convert_layout_drop_slice_inst_data_to_null(%arg0: vector<1xf32>) -> vector<1xf32> {
    %0 = xegpu.convert_layout %arg0 <{input_layout = #xegpu.layout<inst_data = [1]>, target_layout = #xegpu.slice<#xegpu.layout<inst_data = [1, 1, 16]>, dims = [1, 2]>}> : vector<1xf32>
    gpu.return %0 : vector<1xf32>
  }
}

// -----

#lb = #xegpu.layout<inst_data = [4, 32, 2], lane_layout = [1, 16, 1], lane_data = [4, 1, 2]>
#b = #xegpu.layout<inst_data = [4, 16, 2], lane_layout = [1, 16, 1], lane_data = [4, 1, 1]>

gpu.module @test_kernel {
  //CHECK: gpu.func @convert_layout([[arg0:%.+]]: vector<8x32x2xf16>) -> vector<8x32x2xf16> {
  //CHECK: [[cst:%.+]] = arith.constant dense<0.000000e+00> : vector<8x32x2xf16>
  //CHECK: [[e0:%.+]] = vector.extract_strided_slice [[arg0]] offsets = [0, 0, 0], sizes = [4, 32, 2], strides = [1, 1, 1] : vector<8x32x2xf16> to vector<4x32x2xf16>
  //CHECK: [[c0:%.+]] = xegpu.convert_layout [[e0]] <{input_layout = #xegpu.layout<lane_layout = [1, 16, 1], lane_data = [4, 1, 2]>, target_layout = #xegpu.layout<lane_layout = [1, 16, 1], lane_data = [4, 1, 1]>}> : vector<4x32x2xf16>
  //CHECK: [[e2:%.+]] = vector.extract_strided_slice [[c0]] offsets = [0, 0, 0], sizes = [4, 16, 2], strides = [1, 1, 1] : vector<4x32x2xf16> to vector<4x16x2xf16>
  //CHECK: [[e3:%.+]] = vector.extract_strided_slice [[c0]] offsets = [0, 16, 0], sizes = [4, 16, 2], strides = [1, 1, 1] : vector<4x32x2xf16> to vector<4x16x2xf16>
  //CHECK: [[e1:%.+]] = vector.extract_strided_slice [[arg0]] offsets = [4, 0, 0], sizes = [4, 32, 2], strides = [1, 1, 1] : vector<8x32x2xf16> to vector<4x32x2xf16>
  //CHECK: [[c1:%.+]] = xegpu.convert_layout [[e1]] <{input_layout = #xegpu.layout<lane_layout = [1, 16, 1], lane_data = [4, 1, 2]>, target_layout = #xegpu.layout<lane_layout = [1, 16, 1], lane_data = [4, 1, 1]>}> : vector<4x32x2xf16>
  //CHECK: [[e4:%.+]] = vector.extract_strided_slice [[c1]] offsets = [0, 0, 0], sizes = [4, 16, 2], strides = [1, 1, 1] : vector<4x32x2xf16> to vector<4x16x2xf16>
  //CHECK: [[e5:%.+]] = vector.extract_strided_slice [[c1]] offsets = [0, 16, 0], sizes = [4, 16, 2], strides = [1, 1, 1] : vector<4x32x2xf16> to vector<4x16x2xf16>
  //CHECK: [[m0:%.+]] = math.exp [[e2]] {layout_result_0 = #xegpu.layout<lane_layout = [1, 16, 1], lane_data = [4, 1, 1]>} : vector<4x16x2xf16>
  //CHECK: [[i0:%.+]] = vector.insert_strided_slice [[m0]], [[cst]] offsets = [0, 0, 0], strides = [1, 1, 1] : vector<4x16x2xf16> into vector<8x32x2xf16>
  //CHECK: [[m1:%.+]] = math.exp [[e3]] {layout_result_0 = #xegpu.layout<lane_layout = [1, 16, 1], lane_data = [4, 1, 1]>} : vector<4x16x2xf16>
  //CHECK: [[i1:%.+]] = vector.insert_strided_slice [[m1]], [[i0]] offsets = [0, 16, 0], strides = [1, 1, 1] : vector<4x16x2xf16> into vector<8x32x2xf16>
  //CHECK: [[m2:%.+]] = math.exp [[e4]] {layout_result_0 = #xegpu.layout<lane_layout = [1, 16, 1], lane_data = [4, 1, 1]>} : vector<4x16x2xf16>
  //CHECK: [[i2:%.+]] = vector.insert_strided_slice [[m2]], [[i1]] offsets = [4, 0, 0], strides = [1, 1, 1] : vector<4x16x2xf16> into vector<8x32x2xf16>
  //CHECK: [[m3:%.+]] = math.exp [[e5]] {layout_result_0 = #xegpu.layout<lane_layout = [1, 16, 1], lane_data = [4, 1, 1]>} : vector<4x16x2xf16>
  //CHECK: [[i3:%.+]] = vector.insert_strided_slice [[m3]], [[i2]] offsets = [4, 16, 0], strides = [1, 1, 1] : vector<4x16x2xf16> into vector<8x32x2xf16>
  //CHECK: gpu.return [[i3]] : vector<8x32x2xf16>

  gpu.func @convert_layout(%B: vector<8x32x2xf16>) -> vector<8x32x2xf16> {
    %b = xegpu.convert_layout %B <{input_layout = #lb, target_layout = #b}> : vector<8x32x2xf16>
    %e = math.exp %b : vector<8x32x2xf16>
    %anchor = xegpu.convert_layout %e <{target_layout = #b}> : vector<8x32x2xf16>
    gpu.return %e : vector<8x32x2xf16>
  }
}

// -----

// Test regrouping when input and target inst_data differ ([8, 16] vs [8, 64]).
#in = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>
#tgt = #xegpu.layout<inst_data = [8, 64], lane_layout = [1, 16], lane_data = [1, 4]>

gpu.module @test_kernel {
  //CHECK-LABEL: gpu.func @convert_layout_regroup
  //CHECK-SAME: ([[arg0:%.+]]: vector<16x64xbf16>)
  //CHECK: vector.extract_strided_slice [[arg0]] offsets = [0, 0], sizes = [8, 16]
  //CHECK: math.exp {{.*}} : vector<8x16xbf16>
  //CHECK-NOT: vector.extract_strided_slice [[arg0]] {{.*}}sizes = [8, 64]
  //CHECK: vector.insert_strided_slice {{.*}} : vector<8x16xbf16> into vector<8x64xbf16>
  //CHECK: xegpu.convert_layout {{.*}} : vector<8x64xbf16>
  //CHECK: vector.insert_strided_slice {{.*}} : vector<8x64xbf16> into vector<16x64xbf16>
  gpu.func @convert_layout_regroup(%a: vector<16x64xbf16>) -> vector<16x64xbf16> {
    %p = math.exp %a {layout_result_0 = #in} : vector<16x64xbf16>
    %0 = xegpu.convert_layout %p <{input_layout = #in, target_layout = #tgt}> : vector<16x64xbf16>
    gpu.return %0 : vector<16x64xbf16>
  }
}

// -----

// Test regrouping when input and target inst_data differ ([8, 64] vs [8, 16]).
#in = #xegpu.layout<inst_data = [8, 64], lane_layout = [1, 16], lane_data = [1, 4]>
#tgt = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>

gpu.module @test_kernel {
  //CHECK-LABEL: gpu.func @convert_layout_regroup_swapped
  //CHECK-SAME: ([[arg0:%.+]]: vector<16x64xbf16>)
  //CHECK: vector.extract_strided_slice [[arg0]] offsets = [0, 0], sizes = [8, 64], strides = [1, 1] : vector<16x64xbf16> to vector<8x64xbf16>
  //CHECK-NOT: vector.extract_strided_slice [[arg0]] {{.*}}sizes = [8, 16]
  //CHECK: [[cvt:%.+]] = xegpu.convert_layout {{.*}} : vector<8x64xbf16>
  //CHECK: vector.extract_strided_slice [[cvt]] {{.*}}sizes = [8, 16]{{.*}} : vector<8x64xbf16> to vector<8x16xbf16>
  //CHECK: vector.insert_strided_slice {{.*}} : vector<8x16xbf16> into vector<16x64xbf16>
  gpu.func @convert_layout_regroup_swapped(%a: vector<16x64xbf16>) -> vector<16x64xbf16> {
    %p = math.exp %a {layout_result_0 = #in} : vector<16x64xbf16>
    %0 = xegpu.convert_layout %p <{input_layout = #in, target_layout = #tgt}> : vector<16x64xbf16>
    gpu.return %0 : vector<16x64xbf16>
  }
}

// -----
gpu.module @test_kernel {
  //CHECK-LABEL: unroll_load_matrix
  gpu.func @unroll_load_matrix(%arg0: memref<4096xi8, 3>) -> vector<32x32xf32> {
    %0 = xegpu.create_mem_desc %arg0 : memref<4096xi8, 3> -> !xegpu.mem_desc<32x32xf32>
    //CHECK-COUNT-8: xegpu.load_matrix {{.*}} : !xegpu.mem_desc<32x32xf32>, index, index -> vector<8x16xf32>
    //CHECK-COUNT-8: vector.insert_strided_slice {{.*}} : vector<8x16xf32> into vector<32x32xf32>
    %1 = xegpu.load_matrix %0[0, 0] <{layout = #xegpu.layout<inst_data = [8, 16]>}> : !xegpu.mem_desc<32x32xf32> -> vector<32x32xf32>
    gpu.return %1: vector<32x32xf32>
  }
}

// -----
gpu.module @test_kernel {
  // CHECK-LABEL: unroll_store_matrix
  gpu.func @unroll_store_matrix(%value: vector<1x32xf32>, %arg0 : memref<32768xi8, 3>) {
    %mdesc = xegpu.create_mem_desc %arg0 : memref<32768xi8, 3> -> !xegpu.mem_desc<64x128xf32>
    // CHECK-COUNT-2:  xegpu.store_matrix {{.*}} : vector<1x16xf32>, !xegpu.mem_desc<64x128xf32>, index, index
    xegpu.store_matrix %value, %mdesc[0, 0] <{layout = #xegpu.layout<inst_data = [1, 16]>}> : vector<1x32xf32>, !xegpu.mem_desc<64x128xf32>
    gpu.return
  }
}

// -----
gpu.module @test_kernel {
  // CHECK-LABEL: load_with_offsets
  // CHECK-COUNT-2: xegpu.load  {{.*}}[{{.*}}], {{.*}} <{l1_hint = #xegpu.cache_hint<cached>}> : ui64, vector<16xindex>, vector<16xi1> -> vector<16xf32>
  gpu.func @load_with_offsets(%src: ui64) -> vector<32xf32> {
      %cst = arith.constant dense<[
      0,   8,  16,  24,  32,  40,  48,  56,
      64,  72,  80,  88,  96, 104, 112, 120,
      128, 136, 144, 152, 160, 168, 176, 184,
      192, 200, 208, 216, 224, 232, 240, 248
      ]> : vector<32xindex>

      %c17 = arith.constant 17: index
      %mask = vector.create_mask %c17 : vector<32xi1>
      %ld = xegpu.load %src[%cst], %mask <{layout = #xegpu.layout<inst_data = [16]>, l1_hint = #xegpu.cache_hint<cached>}> : ui64, vector<32xindex>, vector<32xi1> -> vector<32xf32>

      gpu.return %ld : vector<32xf32>
  }
}

// -----
gpu.module @test_kernel {
  // CHECK-LABEL: store_with_offsets
  // CHECK-COUNT-2: xegpu.store  {{.*}}[{{.*}}], {{.*}} <{l1_hint = #xegpu.cache_hint<cached>}> : vector<16xf32>, ui64, vector<16xindex>, vector<16xi1>
  gpu.func @store_with_offsets(%src: ui64) {
      %cst = arith.constant dense<[
      0,   8,  16,  24,  32,  40,  48,  56,
      64,  72,  80,  88,  96, 104, 112, 120,
      128, 136, 144, 152, 160, 168, 176, 184,
      192, 200, 208, 216, 224, 232, 240, 248
      ]> : vector<32xindex>

      %c17 = arith.constant 17: index
      %mask = vector.create_mask %c17 : vector<32xi1>

      %st_vec = arith.constant dense<1023.0>: vector<32xf32>
      xegpu.store %st_vec, %src[%cst], %mask <{layout = #xegpu.layout<inst_data = [16]>, l1_hint = #xegpu.cache_hint<cached>}> : vector<32xf32>, ui64, vector<32xindex>, vector<32xi1>

      gpu.return
  }
}

// -----
gpu.module @test_kernel {
  // CHECK-LABEL: preserve_unit_dim_of_load_inst_data
  // CHECK-SAME: [[arg0:%.+]]: ui64
  // CHECK: [[cst:%.+]] = arith.constant dense<0.000000e+00> : vector<1x1x32xf32>
  // CHECK: [[cst_0:%.+]] = arith.constant dense<true> : vector<1x1x16xi1>
  // CHECK: [[cst_1:%.+]] = arith.constant dense<{{.*}}> : vector<1x1x16xindex>
  // CHECK: [[cst_2:%.+]] = arith.constant dense<{{.*}}> : vector<1x1x16xindex>
  // CHECK: [[ld_0:%.+]] = xegpu.load [[arg0]][[[cst_1]]], [[cst_0]] <{l1_hint = #xegpu.cache_hint<cached>}> : ui64, vector<1x1x16xindex>, vector<1x1x16xi1> -> vector<1x1x16xf32>
  // CHECK: [[ld_1:%.+]] = xegpu.load [[arg0]][[[cst_2]]], [[cst_0]] <{l1_hint = #xegpu.cache_hint<cached>}> : ui64, vector<1x1x16xindex>, vector<1x1x16xi1> -> vector<1x1x16xf32>
  // CHECK: [[ins_0:%.+]] = vector.insert_strided_slice [[ld_0]], [[cst]] offsets = [0, 0, 0], strides = [1, 1, 1] : vector<1x1x16xf32> into vector<1x1x32xf32>
  // CHECK: [[ins_1:%.+]] = vector.insert_strided_slice [[ld_1]], [[ins_0]] offsets = [0, 0, 16], strides = [1, 1, 1] : vector<1x1x16xf32> into vector<1x1x32xf32>
  gpu.func @preserve_unit_dim_of_load_inst_data(%src: ui64) -> vector<1x1x32xf32> {
      %cst = arith.constant dense<[[
      [0,   8,  16,  24,  32,  40,  48,  56,
      64,  72,  80,  88,  96, 104, 112, 120,
      128, 136, 144, 152, 160, 168, 176, 184,
      192, 200, 208, 216, 224, 232, 240, 248]
      ]]> : vector<1x1x32xindex>

      %mask = arith.constant dense<true> : vector<1x1x32xi1>
      %ld = xegpu.load %src[%cst], %mask <{layout = #xegpu.layout<inst_data = [1, 1, 16]>, l1_hint = #xegpu.cache_hint<cached>}> : ui64, vector<1x1x32xindex>, vector<1x1x32xi1> -> vector<1x1x32xf32>

      gpu.return %ld : vector<1x1x32xf32>
  }
}

// -----
#l = #xegpu.layout<inst_data = [1, 16]>
gpu.module @test_kernel {
  // CHECK-LABEL: load_store_nd_with_offsets
  // CHECK-SAME: [[arg0:%.+]]: memref<1024x1024xf32>, [[arg1:%.+]]: memref<1024x1024xf32>, [[arg2:%.+]]: memref<1024x1024xf32>
  // CHECK-DAG: [[c16:%.+]] = arith.constant 16 : index
  // CHECK-DAG: [[c0:%.+]] = arith.constant 0 : index
  // CHECK: [[tdesc_a:%.+]] = xegpu.create_nd_tdesc [[arg0]] : memref<1024x1024xf32> -> !xegpu.tensor_desc<1x16xf32>
  // CHECK: [[tdesc_b:%.+]] = xegpu.create_nd_tdesc [[arg1]] : memref<1024x1024xf32> -> !xegpu.tensor_desc<1x16xf32>
  // CHECK: [[tdesc_c:%.+]] = xegpu.create_nd_tdesc [[arg2]] : memref<1024x1024xf32> -> !xegpu.tensor_desc<1x16xf32>
  // CHECK: [[ld_a0:%.+]] = xegpu.load_nd [[tdesc_a]][[[c0]], [[c0]]]  : !xegpu.tensor_desc<1x16xf32> -> vector<1x16xf32>
  // CHECK: [[ld_a1:%.+]] = xegpu.load_nd [[tdesc_a]][[[c0]], [[c16]]]  : !xegpu.tensor_desc<1x16xf32> -> vector<1x16xf32>
  // CHECK: [[ld_b0:%.+]] = xegpu.load_nd [[tdesc_b]][[[c0]], [[c0]]]  : !xegpu.tensor_desc<1x16xf32> -> vector<1x16xf32>
  // CHECK: [[ld_b1:%.+]] = xegpu.load_nd [[tdesc_b]][[[c0]], [[c16]]]  : !xegpu.tensor_desc<1x16xf32> -> vector<1x16xf32>
  // CHECK: [[add0:%.+]] = arith.addf [[ld_a0]], [[ld_b0]] : vector<1x16xf32>
  // CHECK: [[add1:%.+]] = arith.addf [[ld_a1]], [[ld_b1]] : vector<1x16xf32>
  // CHECK: xegpu.store_nd [[add0]], [[tdesc_c]][[[c0]], [[c0]]]  : vector<1x16xf32>, !xegpu.tensor_desc<1x16xf32>
  // CHECK: xegpu.store_nd [[add1]], [[tdesc_c]][[[c0]], [[c16]]]  : vector<1x16xf32>, !xegpu.tensor_desc<1x16xf32>
  gpu.func @load_store_nd_with_offsets(%A: memref<1024x1024xf32>, %B: memref<1024x1024xf32>, %C: memref<1024x1024xf32>) {
    %c0 = arith.constant 0 : index

    %a_tdesc = xegpu.create_nd_tdesc %A : memref<1024x1024xf32> -> !xegpu.tensor_desc<1x32xf32, #l>
    %b_tdesc = xegpu.create_nd_tdesc %B : memref<1024x1024xf32> -> !xegpu.tensor_desc<1x32xf32, #l>
    %c_tdesc = xegpu.create_nd_tdesc %C : memref<1024x1024xf32> -> !xegpu.tensor_desc<1x32xf32, #l>

    %a = xegpu.load_nd %a_tdesc[%c0, %c0] <{layout = #l}>: !xegpu.tensor_desc<1x32xf32, #l> -> vector<1x32xf32>
    %b = xegpu.load_nd %b_tdesc[%c0, %c0] <{layout = #l}>: !xegpu.tensor_desc<1x32xf32, #l> -> vector<1x32xf32>

    %result = arith.addf %a, %b : vector<1x32xf32>
    xegpu.store_nd %result, %c_tdesc[%c0, %c0] <{layout = #l}>: vector<1x32xf32>, !xegpu.tensor_desc<1x32xf32, #l>
    gpu.return
  }
}

// -----
#inst_data = #xegpu.layout<inst_data = [1, 1, 16]>
gpu.module @test_kernel {
  // CHECK-LABEL: load_add_store_leading_unit_dims
  // CHECK-SAME: [[arg0:%.+]]: ui64, [[arg1:%.+]]: ui64, [[arg2:%.+]]: ui64
    // CHECK: [[c0:%.+]] = arith.constant dense<true> : vector<1x1x16xi1>
    // CHECK: [[c1:%.+]] = arith.constant dense<[{{\[\[}}0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120]]]> : vector<1x1x16xindex>
    // CHECK: [[c2:%.+]] = arith.constant dense<[{{\[\[}}128, 136, 144, 152, 160, 168, 176, 184, 192, 200, 208, 216, 224, 232, 240, 248]]]> : vector<1x1x16xindex>
    // CHECK: [[v0:%.+]] = xegpu.load [[arg0]]{{\[}}[[c1]]], [[c0]]
    // CHECK-SAME: ui64, vector<1x1x16xindex>, vector<1x1x16xi1> -> vector<1x1x16xf32>
    // CHECK: [[v1:%.+]] = xegpu.load [[arg0]]{{\[}}[[c2]]], [[c0]]
    // CHECK-SAME: ui64, vector<1x1x16xindex>, vector<1x1x16xi1> -> vector<1x1x16xf32>
    // CHECK: [[v2:%.+]] = xegpu.load [[arg1]]{{\[}}[[c1]]], [[c0]]
    // CHECK-SAME: ui64, vector<1x1x16xindex>, vector<1x1x16xi1> -> vector<1x1x16xf32>
    // CHECK: [[v3:%.+]] = xegpu.load [[arg1]]{{\[}}[[c2]]], [[c0]]
    // CHECK-SAME: ui64, vector<1x1x16xindex>, vector<1x1x16xi1> -> vector<1x1x16xf32>
    // CHECK: [[v4:%.+]] = arith.addf [[v0]], [[v2]] : vector<1x1x16xf32>
    // CHECK: [[v5:%.+]] = arith.addf [[v1]], [[v3]] : vector<1x1x16xf32>
    // CHECK: xegpu.store [[v4]], [[arg2]]{{\[}}[[c1]]], [[c0]]
    // CHECK-SAME: vector<1x1x16xf32>, ui64, vector<1x1x16xindex>, vector<1x1x16xi1>
    // CHECK: xegpu.store [[v5]], [[arg2]]{{\[}}[[c2]]], [[c0]]
    // CHECK-SAME: vector<1x1x16xf32>, ui64, vector<1x1x16xindex>, vector<1x1x16xi1>
  gpu.func @load_add_store_leading_unit_dims(%A: ui64, %B: ui64, %C: ui64) {
    %cst = arith.constant dense<[
      [[0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120,
        128, 136, 144, 152, 160, 168, 176, 184, 192, 200, 208, 216, 224, 232, 240, 248]]
    ]> : vector<1x1x32xindex>
    %mask = arith.constant dense<true> : vector<1x1x32xi1>
    %a = xegpu.load %A[%cst], %mask <{layout = #inst_data, l1_hint = #xegpu.cache_hint<cached>}> : ui64, vector<1x1x32xindex>, vector<1x1x32xi1> -> vector<1x1x32xf32>
    %b = xegpu.load %B[%cst], %mask <{layout = #inst_data, l1_hint = #xegpu.cache_hint<cached>}> : ui64, vector<1x1x32xindex>, vector<1x1x32xi1> -> vector<1x1x32xf32>
    %addf = arith.addf %a, %b : vector<1x1x32xf32>
    xegpu.store %addf, %C[%cst], %mask <{layout = #inst_data, l1_hint = #xegpu.cache_hint<cached>}> : vector<1x1x32xf32>, ui64, vector<1x1x32xindex>, vector<1x1x32xi1>
    gpu.return
  }
}

// -----
#l1 = #xegpu.layout<inst_data = [8, 32]>
#l2 = #xegpu.layout<inst_data = [32, 16]>
#l3 = #xegpu.layout<inst_data = [8, 16]>
#l1_scale = #xegpu.layout<inst_data = [8, 1]>
#l2_scale = #xegpu.layout<inst_data = [1, 16]>
gpu.module @test_kernel {
  // CHECK-LABEL: gpu.func @dpas_mx(
  gpu.func @dpas_mx(%A: memref<1024x1024xf4E2M1FN>, %B: memref<1024x1024xf4E2M1FN>, %C: memref<1024x1024xf32>, %scale_a: memref<1024x64xf8E8M0FNU>, %scale_b: memref<64x1024xf8E8M0FNU>) {
    %c0 = arith.constant 0 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    %c1024 = arith.constant 1024 : index
    %block_id_x = gpu.block_id x
    %block_id_y = gpu.block_id y
    %m = arith.muli %block_id_x, %c16 : index
    %n = arith.muli %block_id_y, %c32 : index

    %c_tdesc = xegpu.create_nd_tdesc %C : memref<1024x1024xf32> -> !xegpu.tensor_desc<16x32xf32, #l3>
    // CHECK: %[[CINIT00:.*]] = xegpu.load_nd {{.*}}[%c0, %c0] {{.*}} -> vector<8x16xf32>
    // CHECK-NEXT: %[[CINIT01:.*]] = xegpu.load_nd {{.*}}[%c0, %c16] {{.*}} -> vector<8x16xf32>
    // CHECK-NEXT: %[[CINIT10:.*]] = xegpu.load_nd {{.*}}[%c8, %c0] {{.*}} -> vector<8x16xf32>
    // CHECK-NEXT: %[[CINIT11:.*]] = xegpu.load_nd {{.*}}[%c8, %c16] {{.*}} -> vector<8x16xf32>
    %c_init = xegpu.load_nd %c_tdesc[0, 0] <{layout = #l3}>: !xegpu.tensor_desc<16x32xf32, #l3> -> vector<16x32xf32>

    %a_tdesc = xegpu.create_nd_tdesc %A : memref<1024x1024xf4E2M1FN> -> !xegpu.tensor_desc<16x64xf4E2M1FN, #l1>
    %b_tdesc = xegpu.create_nd_tdesc %B : memref<1024x1024xf4E2M1FN> -> !xegpu.tensor_desc<64x32xf4E2M1FN, #l2>
    %scale_a_tdesc = xegpu.create_nd_tdesc %scale_a : memref<1024x64xf8E8M0FNU> -> !xegpu.tensor_desc<16x2xf8E8M0FNU, #l1_scale>
    %scale_b_tdesc = xegpu.create_nd_tdesc %scale_b : memref<64x1024xf8E8M0FNU> -> !xegpu.tensor_desc<2x32xf8E8M0FNU, #l2_scale>

    %out = scf.for %k = %c0 to %c1024 step %c64
      iter_args(%arg2 = %c_init)
      -> (vector<16x32xf32>) {
      // CHECK: %[[LOOP:.*]]:4 = scf.for {{.*}} iter_args(%[[C00:[^ ]+]] = %[[CINIT00]], %[[C01:[^ ]+]] = %[[CINIT01]], %[[C10:[^ ]+]] = %[[CINIT10]], %[[C11:[^ ]+]] = %[[CINIT11]])
      // CHECK: %[[A00:.*]] = xegpu.load_nd {{.*}} -> vector<8x32xf4E2M1FN>
      // CHECK: %[[A01:.*]] = xegpu.load_nd {{.*}} -> vector<8x32xf4E2M1FN>
      // CHECK: %[[A10:.*]] = xegpu.load_nd {{.*}} -> vector<8x32xf4E2M1FN>
      // CHECK: %[[A11:.*]] = xegpu.load_nd {{.*}} -> vector<8x32xf4E2M1FN>
      %a = xegpu.load_nd %a_tdesc[%c0, %k] <{layout = #l1}>: !xegpu.tensor_desc<16x64xf4E2M1FN, #l1> -> vector<16x64xf4E2M1FN>
      // CHECK: %[[B00:.*]] = xegpu.load_nd {{.*}} -> vector<32x16xf4E2M1FN>
      // CHECK: %[[B01:.*]] = xegpu.load_nd {{.*}} -> vector<32x16xf4E2M1FN>
      // CHECK: %[[B10:.*]] = xegpu.load_nd {{.*}} -> vector<32x16xf4E2M1FN>
      // CHECK: %[[B11:.*]] = xegpu.load_nd {{.*}} -> vector<32x16xf4E2M1FN>
      %b = xegpu.load_nd %b_tdesc[%k, %c0] <{layout = #l2}>: !xegpu.tensor_desc<64x32xf4E2M1FN, #l2> -> vector<64x32xf4E2M1FN>
      // CHECK: %[[SA00:.*]] = xegpu.load_nd %{{[^[]+}}[%c0, %c0] {{.*}} -> vector<8x1xf8E8M0FNU>
      // CHECK-NEXT: %[[SA01:.*]] = xegpu.load_nd %{{[^[]+}}[%c0, %c1] {{.*}} -> vector<8x1xf8E8M0FNU>
      // CHECK-NEXT: %[[SA10:.*]] = xegpu.load_nd %{{[^[]+}}[%c8, %c0] {{.*}} -> vector<8x1xf8E8M0FNU>
      // CHECK-NEXT: %[[SA11:.*]] = xegpu.load_nd %{{[^[]+}}[%c8, %c1] {{.*}} -> vector<8x1xf8E8M0FNU>
      %sa = xegpu.load_nd %scale_a_tdesc[%c0, %c0] <{layout = #l1_scale}>: !xegpu.tensor_desc<16x2xf8E8M0FNU, #l1_scale> -> vector<16x2xf8E8M0FNU>
      // CHECK-NEXT: %[[SB00:.*]] = xegpu.load_nd %{{[^[]+}}[%c0, %c0] {{.*}} -> vector<1x16xf8E8M0FNU>
      // CHECK-NEXT: %[[SB01:.*]] = xegpu.load_nd %{{[^[]+}}[%c0, %c16] {{.*}} -> vector<1x16xf8E8M0FNU>
      // CHECK-NEXT: %[[SB10:.*]] = xegpu.load_nd %{{[^[]+}}[%c1, %c0] {{.*}} -> vector<1x16xf8E8M0FNU>
      // CHECK-NEXT: %[[SB11:.*]] = xegpu.load_nd %{{[^[]+}}[%c1, %c16] {{.*}} -> vector<1x16xf8E8M0FNU>
      %sb = xegpu.load_nd %scale_b_tdesc[%c0, %c0] <{layout = #l2_scale}>: !xegpu.tensor_desc<2x32xf8E8M0FNU, #l2_scale> -> vector<2x32xf8E8M0FNU>
      // Emit N, then M, with the two K updates adjacent for each accumulator.
      // CHECK-NEXT: %[[P00:.*]] = xegpu.dpas_mx %[[A00]], %[[B00]], %[[C00]] scale_a = %[[SA00]] scale_b = %[[SB00]]
      // CHECK-NEXT: %[[R00:.*]] = xegpu.dpas_mx %[[A01]], %[[B10]], %[[P00]] scale_a = %[[SA01]] scale_b = %[[SB10]]
      // CHECK-NEXT: %[[P10:.*]] = xegpu.dpas_mx %[[A10]], %[[B00]], %[[C10]] scale_a = %[[SA10]] scale_b = %[[SB00]]
      // CHECK-NEXT: %[[R10:.*]] = xegpu.dpas_mx %[[A11]], %[[B10]], %[[P10]] scale_a = %[[SA11]] scale_b = %[[SB10]]
      // CHECK-NEXT: %[[P01:.*]] = xegpu.dpas_mx %[[A00]], %[[B01]], %[[C01]] scale_a = %[[SA00]] scale_b = %[[SB01]]
      // CHECK-NEXT: %[[R01:.*]] = xegpu.dpas_mx %[[A01]], %[[B11]], %[[P01]] scale_a = %[[SA01]] scale_b = %[[SB11]]
      // CHECK-NEXT: %[[P11:.*]] = xegpu.dpas_mx %[[A10]], %[[B01]], %[[C11]] scale_a = %[[SA10]] scale_b = %[[SB01]]
      // CHECK-NEXT: %[[R11:.*]] = xegpu.dpas_mx %[[A11]], %[[B11]], %[[P11]] scale_a = %[[SA11]] scale_b = %[[SB11]]
      // CHECK-NEXT: scf.yield %[[R00]], %[[R01]], %[[R10]], %[[R11]]
      %c = xegpu.dpas_mx %a, %b, %arg2 scale_a = %sa scale_b = %sb <{layout_a=#l1, layout_b = #l2, layout_cd = #l3, layout_a_scale = #l1_scale, layout_b_scale = #l2_scale}> {layout_result_0 = #l3}: (vector<16x64xf4E2M1FN>, vector<64x32xf4E2M1FN>, vector<16x32xf32>, vector<16x2xf8E8M0FNU>, vector<2x32xf8E8M0FNU>) -> vector<16x32xf32>
      scf.yield %c : vector<16x32xf32>
    } {layout_result_0 = #l3}
    // CHECK: xegpu.store_nd %[[LOOP]]#0, {{.*}}[%c0, %c0]
    // CHECK-NEXT: xegpu.store_nd %[[LOOP]]#1, {{.*}}[%c0, %c16]
    // CHECK-NEXT: xegpu.store_nd %[[LOOP]]#2, {{.*}}[%c8, %c0]
    // CHECK-NEXT: xegpu.store_nd %[[LOOP]]#3, {{.*}}[%c8, %c16]
    xegpu.store_nd %out, %c_tdesc[0, 0] <{layout = #l3}>: vector<16x32xf32>, !xegpu.tensor_desc<16x32xf32, #l3>
    gpu.return
  }
}

// -----
// Test 3D batch dimension unrolling for dpas, load_nd, store_nd
#a_3d = #xegpu.layout<inst_data = [1, 8, 16]>
#b_3d = #xegpu.layout<inst_data = [1, 16, 16]>
#c_3d = #xegpu.layout<inst_data = [1, 8, 16]>
gpu.module @test_kernel {
  // CHECK-LABEL: func @gemm_3d_batch_blocking
  gpu.func @gemm_3d_batch_blocking(%A: memref<4x8x32xf16>, %B: memref<4x32x16xf16>, %C: memref<4x8x16xf32>) {
    %c0 = arith.constant 0 : index
    %c_tdesc = xegpu.create_nd_tdesc %C : memref<4x8x16xf32> -> !xegpu.tensor_desc<4x8x16xf32, #c_3d>
    // CHECK-COUNT-4: xegpu.load_nd {{.*}} -> vector<1x8x16xf32>
    %c_init = xegpu.load_nd %c_tdesc[0, 0, 0] <{layout = #c_3d}>: !xegpu.tensor_desc<4x8x16xf32, #c_3d> -> vector<4x8x16xf32>
    %a_tdesc = xegpu.create_nd_tdesc %A : memref<4x8x32xf16> -> !xegpu.tensor_desc<4x8x32xf16, #a_3d>
    %b_tdesc = xegpu.create_nd_tdesc %B : memref<4x32x16xf16> -> !xegpu.tensor_desc<4x32x16xf16, #b_3d>
    // CHECK-COUNT-8: xegpu.load_nd {{.*}} -> vector<1x8x16xf16>
    %a = xegpu.load_nd %a_tdesc[0, 0, 0] <{layout = #a_3d}>: !xegpu.tensor_desc<4x8x32xf16, #a_3d> -> vector<4x8x32xf16>
    // CHECK-COUNT-8: xegpu.load_nd {{.*}} -> vector<1x16x16xf16>
    %b = xegpu.load_nd %b_tdesc[0, 0, 0] <{layout = #b_3d}>: !xegpu.tensor_desc<4x32x16xf16, #b_3d> -> vector<4x32x16xf16>
    // CHECK-COUNT-8: xegpu.dpas {{[^<]*}} : vector<1x8x16xf16>, vector<1x16x16xf16>, vector<1x8x16xf32> -> vector<1x8x16xf32>
    %d = xegpu.dpas %a, %b, %c_init <{layout_a = #a_3d, layout_b = #b_3d, layout_cd = #c_3d}>
      : vector<4x8x32xf16>, vector<4x32x16xf16>, vector<4x8x16xf32> -> vector<4x8x16xf32>
    // CHECK-COUNT-4: xegpu.store_nd {{.*}} : vector<1x8x16xf32>, !xegpu.tensor_desc<1x8x16xf32>
    xegpu.store_nd %d, %c_tdesc[0, 0, 0] <{layout = #c_3d}>: vector<4x8x16xf32>, !xegpu.tensor_desc<4x8x16xf32, #c_3d>
    gpu.return
  }
}

// -----
// Test 3D batch dimension unrolling for dpas_mx with scale_a and scale_b
#a_3d_mx = #xegpu.layout<inst_data = [1, 8, 64]>
#b_3d_mx = #xegpu.layout<inst_data = [1, 64, 16]>
#c_3d_mx = #xegpu.layout<inst_data = [1, 8, 16]>
#sa_3d = #xegpu.layout<inst_data = [1, 8, 2]>
#sb_3d = #xegpu.layout<inst_data = [1, 2, 16]>
gpu.module @test_kernel {
  // CHECK-LABEL: func @dpas_mx_3d_batch_blocking
  gpu.func @dpas_mx_3d_batch_blocking(%A: memref<2x16x64xf4E2M1FN>, %B: memref<2x64x32xf4E2M1FN>, %C: memref<2x16x32xf32>, %SA: memref<2x16x2xf8E8M0FNU>, %SB: memref<2x2x32xf8E8M0FNU>) {
    %c0 = arith.constant 0 : index
    %c_tdesc = xegpu.create_nd_tdesc %C : memref<2x16x32xf32> -> !xegpu.tensor_desc<2x16x32xf32, #c_3d_mx>
    // CHECK-COUNT-8: xegpu.load_nd {{.*}} -> vector<1x8x16xf32>
    %c_init = xegpu.load_nd %c_tdesc[0, 0, 0] <{layout = #c_3d_mx}>: !xegpu.tensor_desc<2x16x32xf32, #c_3d_mx> -> vector<2x16x32xf32>
    %a_tdesc = xegpu.create_nd_tdesc %A : memref<2x16x64xf4E2M1FN> -> !xegpu.tensor_desc<2x16x64xf4E2M1FN, #a_3d_mx>
    %b_tdesc = xegpu.create_nd_tdesc %B : memref<2x64x32xf4E2M1FN> -> !xegpu.tensor_desc<2x64x32xf4E2M1FN, #b_3d_mx>
    %sa_tdesc = xegpu.create_nd_tdesc %SA : memref<2x16x2xf8E8M0FNU> -> !xegpu.tensor_desc<2x16x2xf8E8M0FNU, #sa_3d>
    %sb_tdesc = xegpu.create_nd_tdesc %SB : memref<2x2x32xf8E8M0FNU> -> !xegpu.tensor_desc<2x2x32xf8E8M0FNU, #sb_3d>
    // CHECK-COUNT-4: xegpu.load_nd {{.*}} -> vector<1x8x64xf4E2M1FN>
    %a = xegpu.load_nd %a_tdesc[0, 0, 0] <{layout = #a_3d_mx}>: !xegpu.tensor_desc<2x16x64xf4E2M1FN, #a_3d_mx> -> vector<2x16x64xf4E2M1FN>
    // CHECK-COUNT-4: xegpu.load_nd {{.*}} -> vector<1x64x16xf4E2M1FN>
    %b = xegpu.load_nd %b_tdesc[0, 0, 0] <{layout = #b_3d_mx}>: !xegpu.tensor_desc<2x64x32xf4E2M1FN, #b_3d_mx> -> vector<2x64x32xf4E2M1FN>
    // CHECK-COUNT-4: xegpu.load_nd {{.*}} -> vector<1x8x2xf8E8M0FNU>
    %sa = xegpu.load_nd %sa_tdesc[0, 0, 0] <{layout = #sa_3d}>: !xegpu.tensor_desc<2x16x2xf8E8M0FNU, #sa_3d> -> vector<2x16x2xf8E8M0FNU>
    // CHECK-COUNT-4: xegpu.load_nd {{.*}} -> vector<1x2x16xf8E8M0FNU>
    %sb = xegpu.load_nd %sb_tdesc[0, 0, 0] <{layout = #sb_3d}>: !xegpu.tensor_desc<2x2x32xf8E8M0FNU, #sb_3d> -> vector<2x2x32xf8E8M0FNU>
    // dpas_mx: [2,16,64] x [2,64,32] -> [2,16,32] with scales [2,16,2] and [2,2,32]
    // unrolled: batch=2, M=16/8=2, K=64/64=1, N=32/16=2 -> 2*2*2=8 results (with k-reduction)
    // CHECK-COUNT-8: xegpu.dpas_mx {{[^<]*}} : (vector<1x8x64xf4E2M1FN>, vector<1x64x16xf4E2M1FN>, vector<1x8x16xf32>, vector<1x8x2xf8E8M0FNU>, vector<1x2x16xf8E8M0FNU>) -> vector<1x8x16xf32>
    %d = xegpu.dpas_mx %a, %b, %c_init scale_a = %sa scale_b = %sb
          <{layout_a = #a_3d_mx, layout_b = #b_3d_mx, layout_cd = #c_3d_mx,
           layout_a_scale = #sa_3d, layout_b_scale = #sb_3d}>
        : (vector<2x16x64xf4E2M1FN>, vector<2x64x32xf4E2M1FN>,
           vector<2x16x32xf32>,
           vector<2x16x2xf8E8M0FNU>, vector<2x2x32xf8E8M0FNU>)
        -> vector<2x16x32xf32>
    // CHECK-COUNT-8: xegpu.store_nd {{.*}} : vector<1x8x16xf32>, !xegpu.tensor_desc<1x8x16xf32>
    xegpu.store_nd %d, %c_tdesc[0, 0, 0] <{layout = #c_3d_mx}>: vector<2x16x32xf32>, !xegpu.tensor_desc<2x16x32xf32, #c_3d_mx>
    gpu.return
  }
}

// -----
// Test that an scf.if whose results expand 1:N during blocking is legalized.
#if_a = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>
gpu.module @test_kernel {
  // CHECK-LABEL: func @if_one_to_n_results
  gpu.func @if_one_to_n_results(%c: i1, %p: i64) {
    %c0 = arith.constant 0 : index
    // CHECK: scf.if
    // CHECK-COUNT-8: vector<8x16xf32>
    %r:2 = scf.if %c -> (vector<16x64xf32>, vector<16xf32>) {
      %a = arith.constant dense<1.0> : vector<16x64xf32>
      %b = arith.constant dense<1.0> : vector<16xf32>
      scf.yield %a, %b : vector<16x64xf32>, vector<16xf32>
    } else {
      %a = arith.constant dense<0.0> : vector<16x64xf32>
      %b = arith.constant dense<0.0> : vector<16xf32>
      scf.yield %a, %b : vector<16x64xf32>, vector<16xf32>
    }
    %bc = vector.broadcast %r#1 : vector<16xf32> to vector<64x16xf32>
    %tp = vector.transpose %bc, [1, 0] : vector<64x16xf32> to vector<16x64xf32>
    %add = arith.addf %r#0, %tp : vector<16x64xf32>
    %tr = arith.truncf %add : vector<16x64xf32> to vector<16x64xf16>
    %td = xegpu.create_nd_tdesc %p, shape:[16, 64], strides:[64, 1] : i64 -> !xegpu.tensor_desc<16x64xf16, #if_a>
    xegpu.store_nd %tr, %td[%c0, %c0] <{layout = #if_a}> : vector<16x64xf16>, !xegpu.tensor_desc<16x64xf16, #if_a>
    gpu.return
  }
}

// -----
#l_in = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>
#l_out = #xegpu.layout<inst_data = [1, 64], lane_layout = [1, 16], lane_data = [1, 4]>
gpu.module @test_kernel {
  //CHECK-LABEL: gpu.func @convert_layout_tile_covers_both_layouts
  //CHECK-COUNT-4: xegpu.convert_layout {{.*}} : vector<8x64xbf16>
  //CHECK-NOT: xegpu.convert_layout {{.*}} : vector<8x16xbf16>
  gpu.func @convert_layout_tile_covers_both_layouts(%A: memref<16x128xbf16>, %B: memref<16x128xbf16>) {
    %a_tdesc = xegpu.create_nd_tdesc %A : memref<16x128xbf16> -> !xegpu.tensor_desc<16x128xbf16, #l_in>
    %a = xegpu.load_nd %a_tdesc[0, 0] <{layout = #l_in}> : !xegpu.tensor_desc<16x128xbf16, #l_in> -> vector<16x128xbf16>
    %a1 = xegpu.convert_layout %a <{input_layout = #l_in, target_layout = #l_out}> : vector<16x128xbf16>
    %b_tdesc = xegpu.create_nd_tdesc %B : memref<16x128xbf16> -> !xegpu.tensor_desc<16x128xbf16, #l_out>
    xegpu.store_nd %a1, %b_tdesc[0, 0] <{layout = #l_out}> : vector<16x128xbf16>, !xegpu.tensor_desc<16x128xbf16, #l_out>
    gpu.return
  }
}

// -----
// The unrolled dpas ops walk N in the outer loop and M in the inner loop, so
// consecutive dpas ops use the same B block. Each result still goes to its own
// C block.
#a = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [8, 1]>
#b = #xegpu.layout<inst_data = [16, 16], lane_layout = [1, 16], lane_data = [16, 1]>
#c = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [8, 1]>
gpu.module @test_kernel {
  // CHECK-LABEL: gpu.func @dpas_unroll_order
  // CHECK-DAG: %[[C0:.+]] = arith.constant 0 : index
  // CHECK-DAG: %[[C8:.+]] = arith.constant 8 : index
  // CHECK-DAG: %[[C16:.+]] = arith.constant 16 : index
  // CHECK: %[[A0:.+]] = xegpu.load_nd %{{.+}}[%[[C0]], %[[C0]]] {{.*}} -> vector<8x16xf16>
  // CHECK: %[[A1:.+]] = xegpu.load_nd %{{.+}}[%[[C8]], %[[C0]]] {{.*}} -> vector<8x16xf16>
  // CHECK: %[[B0:.+]] = xegpu.load_nd %{{.+}}[%[[C0]], %[[C0]]] {{.*}} -> vector<16x16xf16>
  // CHECK: %[[B1:.+]] = xegpu.load_nd %{{.+}}[%[[C0]], %[[C16]]] {{.*}} -> vector<16x16xf16>
  // CHECK: %[[D00:.+]] = xegpu.dpas %[[A0]], %[[B0]]
  // CHECK-NEXT: %[[D10:.+]] = xegpu.dpas %[[A1]], %[[B0]]
  // CHECK-NEXT: %[[D01:.+]] = xegpu.dpas %[[A0]], %[[B1]]
  // CHECK-NEXT: %[[D11:.+]] = xegpu.dpas %[[A1]], %[[B1]]
  // CHECK: xegpu.store_nd %[[D00]], %{{.+}}[%[[C0]], %[[C0]]]
  // CHECK: xegpu.store_nd %[[D01]], %{{.+}}[%[[C0]], %[[C16]]]
  // CHECK: xegpu.store_nd %[[D10]], %{{.+}}[%[[C8]], %[[C0]]]
  // CHECK: xegpu.store_nd %[[D11]], %{{.+}}[%[[C8]], %[[C16]]]
  gpu.func @dpas_unroll_order(%A: memref<16x16xf16>, %B: memref<16x32xf16>, %C: memref<16x32xf32>) {
    %a_tdesc = xegpu.create_nd_tdesc %A : memref<16x16xf16> -> !xegpu.tensor_desc<16x16xf16, #a>
    %b_tdesc = xegpu.create_nd_tdesc %B : memref<16x32xf16> -> !xegpu.tensor_desc<16x32xf16, #b>
    %c_tdesc = xegpu.create_nd_tdesc %C : memref<16x32xf32> -> !xegpu.tensor_desc<16x32xf32, #c>
    %a = xegpu.load_nd %a_tdesc[0, 0] <{layout = #a}>: !xegpu.tensor_desc<16x16xf16, #a> -> vector<16x16xf16>
    %b = xegpu.load_nd %b_tdesc[0, 0] <{layout = #b}>: !xegpu.tensor_desc<16x32xf16, #b> -> vector<16x32xf16>
    %c = xegpu.dpas %a, %b <{layout_a = #a, layout_b = #b, layout_cd = #c}>: vector<16x16xf16>, vector<16x32xf16> -> vector<16x32xf32>
    xegpu.store_nd %c, %c_tdesc[0, 0] <{layout = #c}>: vector<16x32xf32>, !xegpu.tensor_desc<16x32xf32, #c>
    gpu.return
  }
}
