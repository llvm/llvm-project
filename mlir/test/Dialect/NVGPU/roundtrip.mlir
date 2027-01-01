// RUN: mlir-opt %s | mlir-opt | FileCheck %s

// CHECK-LABEL: func @ldmatrix(
func.func @ldmatrix(%arg0: memref<?x?xf16, 3>, %x: index, %y: index) {
//      CHECK: nvgpu.ldmatrix %{{.*}}[%{{.*}}, %{{.*}}]
// CHECK-SAME: numTiles = 4 transpose = false : memref<?x?xf16, 3> -> vector<4x2xf16>
  %l = nvgpu.ldmatrix %arg0[%x, %y] numTiles = 4 transpose = false :
    memref<?x?xf16, 3> -> vector<4x2xf16>
  return
}

// CHECK-LABEL: func @mma_sync(
func.func @mma_sync(%arg0: vector<4x2xf16>,
               %arg1: vector<2x2xf16>,
               %arg2: vector<2x2xf16>) -> vector<2x2xf16> {
//       CHECK: nvgpu.mma.sync(%{{.*}}, %{{.*}}, %{{.*}}) mmaShape = [16, 8, 16] : (vector<4x2xf16>, vector<2x2xf16>, vector<2x2xf16>) -> vector<2x2xf16>
  %d = nvgpu.mma.sync(%arg0, %arg1, %arg2) mmaShape = [16, 8, 16] :
    (vector<4x2xf16>, vector<2x2xf16>, vector<2x2xf16>) -> vector<2x2xf16>
  return %d : vector<2x2xf16>
}

// CHECK-LABEL: func @mma_sync_i8_overflow(
func.func @mma_sync_i8_overflow(%arg0: vector<4x4xi8>,
                                %arg1: vector<2x4xi8>,
                                %arg2: vector<2x2xi32>) -> vector<2x2xi32> {
//       CHECK: nvgpu.mma.sync(%{{.*}}, %{{.*}}, %{{.*}}) mmaShape = [16, 8, 32] : (vector<4x4xi8>, vector<2x4xi8>, vector<2x2xi32>) -> vector<2x2xi32>
  %d0 = nvgpu.mma.sync(%arg0, %arg1, %arg2) mmaShape = [16, 8, 32] :
    (vector<4x4xi8>, vector<2x4xi8>, vector<2x2xi32>) -> vector<2x2xi32>
//       CHECK: nvgpu.mma.sync(%{{.*}}, %{{.*}}, %{{.*}}) mmaShape = [16, 8, 32] intOverflowBehavior = <wrapped> : (vector<4x4xi8>, vector<2x4xi8>, vector<2x2xi32>) -> vector<2x2xi32>
  %d1 = nvgpu.mma.sync(%arg0, %arg1, %d0) mmaShape = [16, 8, 32] intOverflowBehavior = <wrapped> :
    (vector<4x4xi8>, vector<2x4xi8>, vector<2x2xi32>) -> vector<2x2xi32>
//       CHECK: nvgpu.mma.sync(%{{.*}}, %{{.*}}, %{{.*}}) mmaShape = [16, 8, 32] intOverflowBehavior = <satfinite> : (vector<4x4xi8>, vector<2x4xi8>, vector<2x2xi32>) -> vector<2x2xi32>
  %d2 = nvgpu.mma.sync(%arg0, %arg1, %d1) mmaShape = [16, 8, 32] intOverflowBehavior = <satfinite> :
    (vector<4x4xi8>, vector<2x4xi8>, vector<2x2xi32>) -> vector<2x2xi32>
  return %d2 : vector<2x2xi32>
}

// CHECK-LABEL: func @mma_sp_sync_f16_16832(
func.func @mma_sp_sync_f16_16832(%arg0: vector<4x2xf16>,
                                 %arg1: vector<4x2xf16>,
                                 %arg2: vector<2x2xf16>,
                                 %arg3: vector<2xi16>) -> vector<2x2xf16> {
  //      CHECK: nvgpu.mma.sp.sync(%{{.*}}, %{{.*}}, %{{.*}}) metadata(%{{.+}}) mmaShape = [16, 8, 32]
  // CHECK-SAME: (vector<4x2xf16>, vector<4x2xf16>, vector<2x2xf16>) -> vector<2x2xf16>
  %d = nvgpu.mma.sp.sync(%arg0, %arg1, %arg2) metadata(%arg3) mmaShape = [16, 8, 32] :
    (vector<4x2xf16>, vector<4x2xf16>, vector<2x2xf16>) -> vector<2x2xf16>
  return %d : vector<2x2xf16>
}

// CHECK-LABEL: func @mma_sp_sync_f16_16816(
func.func @mma_sp_sync_f16_16816(%arg0: vector<2x2xf16>,
                                 %arg1: vector<2x2xf16>,
                                 %arg2: vector<2x2xf16>,
                                 %arg3: vector<2xi16>) -> vector<2x2xf16> {
  //      CHECK: nvgpu.mma.sp.sync(%{{.*}}, %{{.*}}, %{{.*}}) metadata(%{{.+}}) mmaShape = [16, 8, 16]
  // CHECK-SAME: (vector<2x2xf16>, vector<2x2xf16>, vector<2x2xf16>) -> vector<2x2xf16>
  %d = nvgpu.mma.sp.sync(%arg0, %arg1, %arg2) metadata(%arg3) mmaShape = [16, 8, 16] :
    (vector<2x2xf16>, vector<2x2xf16>, vector<2x2xf16>) -> vector<2x2xf16>
  return %d : vector<2x2xf16>
}

// CHECK-LABEL: func @mma_sp_sync_i8_16864(
func.func @mma_sp_sync_i8_16864(%arg0: vector<4x4xi8>,
                                %arg1: vector<4x4xi8>,
                                %arg2: vector<2x2xi32>,
                                %arg3: vector<2xi16>) -> vector<2x2xi32> {
  //      CHECK: nvgpu.mma.sp.sync(%{{.*}}, %{{.*}}, %{{.*}}) metadata(%{{.+}}) mmaShape = [16, 8, 64] :
  // CHECK-SAME: (vector<4x4xi8>, vector<4x4xi8>, vector<2x2xi32>) -> vector<2x2xi32>
  %d = nvgpu.mma.sp.sync(%arg0, %arg1, %arg2) metadata(%arg3) mmaShape = [16, 8, 64] :
    (vector<4x4xi8>, vector<4x4xi8>, vector<2x2xi32>) -> vector<2x2xi32>
  return %d : vector<2x2xi32>
}

// CHECK-LABEL: func @mma_sp_sync_i8_16864_overflow(
func.func @mma_sp_sync_i8_16864_overflow(%arg0: vector<4x4xi8>,
                                         %arg1: vector<4x4xi8>,
                                         %arg2: vector<2x2xi32>,
                                         %arg3: vector<2xi16>) -> vector<2x2xi32> {
  //      CHECK: nvgpu.mma.sp.sync(%{{.*}}, %{{.*}}, %{{.*}}) metadata(%{{.+}}) mmaShape = [16, 8, 64] intOverflowBehavior = <wrapped> :
  // CHECK-SAME: (vector<4x4xi8>, vector<4x4xi8>, vector<2x2xi32>) -> vector<2x2xi32>
  %d0 = nvgpu.mma.sp.sync(%arg0, %arg1, %arg2) metadata(%arg3) mmaShape = [16, 8, 64] intOverflowBehavior = <wrapped> :
    (vector<4x4xi8>, vector<4x4xi8>, vector<2x2xi32>) -> vector<2x2xi32>
  //      CHECK: nvgpu.mma.sp.sync(%{{.*}}, %{{.*}}, %{{.*}}) metadata(%{{.+}}) mmaShape = [16, 8, 64] intOverflowBehavior = <satfinite> :
  // CHECK-SAME: (vector<4x4xi8>, vector<4x4xi8>, vector<2x2xi32>) -> vector<2x2xi32>
  %d1 = nvgpu.mma.sp.sync(%arg0, %arg1, %d0) metadata(%arg3) mmaShape = [16, 8, 64] intOverflowBehavior = <satfinite> :
    (vector<4x4xi8>, vector<4x4xi8>, vector<2x2xi32>) -> vector<2x2xi32>
  return %d1 : vector<2x2xi32>
}

// CHECK-LABEL: func @mma_block_scale_mxf8f6f4(
func.func @mma_block_scale_mxf8f6f4(%a: vector<4x4xf4E2M1FN>, %b: vector<2x4xf8E4M3FN>,
                                    %c: vector<2x2xf32>, %sa: i32, %sb: i32) -> vector<2x2xf32> {
  //      CHECK: nvgpu.mma.block_scale(%{{[a-z0-9]+}}, %{{[a-z0-9]+}}, %{{[a-z0-9]+}}) scales(%{{[a-z0-9]+}}, %{{[a-z0-9]+}})
  // CHECK-SAME: mmaShape = [16, 8, 32] kind = <mxf8f6f4> scaleVecSize = <x1> blockScaleFormat = <ue8m0>
  // CHECK-SAME: byteIdA = 3 threadIdA = 1 byteIdB = 2 threadIdB = 3
  // CHECK-SAME: (vector<4x4xf4E2M1FN>, vector<2x4xf8E4M3FN>, vector<2x2xf32>) -> vector<2x2xf32>
  %d = nvgpu.mma.block_scale (%a, %b, %c) scales (%sa, %sb) mmaShape = [16, 8, 32]
         kind = <mxf8f6f4> scaleVecSize = <x1> blockScaleFormat = <ue8m0>
         byteIdA = 3 threadIdA = 1 byteIdB = 2 threadIdB = 3
       : (vector<4x4xf4E2M1FN>, vector<2x4xf8E4M3FN>, vector<2x2xf32>) -> vector<2x2xf32>
  return %d : vector<2x2xf32>
}

// CHECK-LABEL: func @mma_block_scale_mxf4(
func.func @mma_block_scale_mxf4(%a: vector<4x8xf4E2M1FN>, %b: vector<2x8xf4E2M1FN>,
                                %c: vector<2x2xf32>, %sa: i32, %sb: i32) -> vector<2x2xf32> {
  //      CHECK: nvgpu.mma.block_scale(%{{[a-z0-9]+}}, %{{[a-z0-9]+}}, %{{[a-z0-9]+}}) scales(%{{[a-z0-9]+}}, %{{[a-z0-9]+}})
  // CHECK-SAME: mmaShape = [16, 8, 64] kind = <mxf4> scaleVecSize = <x2> blockScaleFormat = <ue8m0> :
  // CHECK-SAME: (vector<4x8xf4E2M1FN>, vector<2x8xf4E2M1FN>, vector<2x2xf32>) -> vector<2x2xf32>
  %d = nvgpu.mma.block_scale (%a, %b, %c) scales (%sa, %sb) mmaShape = [16, 8, 64]
         kind = <mxf4> scaleVecSize = <x2> blockScaleFormat = <ue8m0>
       : (vector<4x8xf4E2M1FN>, vector<2x8xf4E2M1FN>, vector<2x2xf32>) -> vector<2x2xf32>
  return %d : vector<2x2xf32>
}

// CHECK-LABEL: func @mma_block_scale_mxf4nvf4(
func.func @mma_block_scale_mxf4nvf4(%a: vector<4x8xf4E2M1FN>, %b: vector<2x8xf4E2M1FN>,
                                    %c: vector<2x2xf32>, %sa: i32, %sb: i32) -> vector<2x2xf32> {
  //      CHECK: nvgpu.mma.block_scale(%{{[a-z0-9]+}}, %{{[a-z0-9]+}}, %{{[a-z0-9]+}}) scales(%{{[a-z0-9]+}}, %{{[a-z0-9]+}})
  // CHECK-SAME: mmaShape = [16, 8, 64] kind = <mxf4nvf4> scaleVecSize = <x4> blockScaleFormat = <ue4m3> :
  // CHECK-SAME: (vector<4x8xf4E2M1FN>, vector<2x8xf4E2M1FN>, vector<2x2xf32>) -> vector<2x2xf32>
  %d = nvgpu.mma.block_scale (%a, %b, %c) scales (%sa, %sb) mmaShape = [16, 8, 64]
         kind = <mxf4nvf4> scaleVecSize = <x4> blockScaleFormat = <ue4m3>
       : (vector<4x8xf4E2M1FN>, vector<2x8xf4E2M1FN>, vector<2x2xf32>) -> vector<2x2xf32>
  return %d : vector<2x2xf32>
}

func.func @async_cp(%dst : memref<2x7x5xf32, 3>, %src : memref<4x5xf32>){
  // CHECK-LABEL: func @async_cp
  %c0 = arith.constant 0 : index
  // CHECK: nvgpu.device_async_copy %{{.*}}[{{.*}}, {{.*}}], %{{.*}}[{{.*}}, {{.*}}, {{.*}}], 4 : memref<4x5xf32> to memref<2x7x5xf32, 3>
  %0 = nvgpu.device_async_copy %src[%c0, %c0], %dst[%c0, %c0, %c0], 4 : memref<4x5xf32> to memref<2x7x5xf32, 3>
  // CHECK: %{{.*}} = nvgpu.device_async_create_group
  %token = nvgpu.device_async_create_group %0
  // CHECK: nvgpu.device_async_wait %{{.*}} numGroups = 1
  nvgpu.device_async_wait %token numGroups = 1
  return
}

// CHECK-LABEL: func @warpgroup_mma_init_accumulator
func.func @warpgroup_mma_init_accumulator() {
  // CHECK: %{{.*}} = nvgpu.warpgroup.mma.init.accumulator
  // CHECK-SAME: -> <fragmented = vector<64x128xf32>>
  %acc = nvgpu.warpgroup.mma.init.accumulator
      -> !nvgpu.warpgroup.accumulator<fragmented = vector<64x128xf32>>
  return
}

// CHECK-LABEL: func @warpgroup_mma_store
func.func @warpgroup_mma_store(
    %acc: !nvgpu.warpgroup.accumulator<fragmented = vector<64x128xf32>>,
    %dst: memref<64x128xf32, 3>) {
  // CHECK: nvgpu.warpgroup.mma.store %{{.*}}, %{{.*}} : <fragmented = vector<64x128xf32>> to memref<64x128xf32, 3>
  nvgpu.warpgroup.mma.store %acc, %dst :
      !nvgpu.warpgroup.accumulator<fragmented = vector<64x128xf32>>
      to memref<64x128xf32, 3>
  return
}

// CHECK-LABEL: func @addf
func.func @addf(%f16: f16, %bf16: bf16, %f32: f32, %f64: f64,
                %v8f16: vector<8xf16>, %v2x3f32: vector<2x3xf32>) {
  // CHECK: nvgpu.addf %{{.*}}, %{{.*}} : f16
  %0 = nvgpu.addf %f16, %f16 : f16
  // CHECK: nvgpu.addf %{{.*}}, %{{.*}} : bf16
  %1 = nvgpu.addf %bf16, %bf16 : bf16
  // CHECK: nvgpu.addf %{{.*}}, %{{.*}} : f32
  %2 = nvgpu.addf %f32, %f32 : f32
  // CHECK: nvgpu.addf %{{.*}}, %{{.*}} : f64
  %3 = nvgpu.addf %f64, %f64 : f64
  // CHECK: nvgpu.addf %{{.*}}, %{{.*}} : vector<8xf16>
  %4 = nvgpu.addf %v8f16, %v8f16 : vector<8xf16>
  // CHECK: nvgpu.addf %{{.*}}, %{{.*}} <rnd = rn> : vector<8xf16>
  %5 = nvgpu.addf %v8f16, %v8f16 <{rnd = #nvvm.fp_rnd_mode<rn>}> : vector<8xf16>
  // CHECK: nvgpu.addf %{{.*}}, %{{.*}} <rnd = rz, sat = sat, ftz = true> : vector<2x3xf32>
  %6 = nvgpu.addf %v2x3f32, %v2x3f32 <{rnd = #nvvm.fp_rnd_mode<rz>, sat = #nvvm.sat_mode<sat>, ftz = true}> : vector<2x3xf32>
  return
}

// CHECK-LABEL: func @subf
func.func @subf(%f16: f16, %bf16: bf16, %f32: f32, %f64: f64,
                %v3bf16: vector<3xbf16>, %v2x2f64: vector<2x2xf64>) {
  // CHECK: nvgpu.subf %{{.*}}, %{{.*}} : f16
  %0 = nvgpu.subf %f16, %f16 : f16
  // CHECK: nvgpu.subf %{{.*}}, %{{.*}} : bf16
  %1 = nvgpu.subf %bf16, %bf16 : bf16
  // CHECK: nvgpu.subf %{{.*}}, %{{.*}} <rnd = rm> : f32
  %2 = nvgpu.subf %f32, %f32 <{rnd = #nvvm.fp_rnd_mode<rm>}> : f32
  // CHECK: nvgpu.subf %{{.*}}, %{{.*}} <rnd = rp> : f64
  %3 = nvgpu.subf %f64, %f64 <{rnd = #nvvm.fp_rnd_mode<rp>}> : f64
  // CHECK: nvgpu.subf %{{.*}}, %{{.*}} : vector<3xbf16>
  %4 = nvgpu.subf %v3bf16, %v3bf16 : vector<3xbf16>
  // CHECK: nvgpu.subf %{{.*}}, %{{.*}} : vector<2x2xf64>
  %5 = nvgpu.subf %v2x2f64, %v2x2f64 : vector<2x2xf64>
  return
}
