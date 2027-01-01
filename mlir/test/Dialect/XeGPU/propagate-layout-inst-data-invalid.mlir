// RUN: mlir-opt -xevm-attach-target='chip=cri' -test-xegpu-propagate-layouts="layout-kind=inst" -split-input-file -verify-diagnostics %s

// A shape cast that splits one source dim into several result dims can only
// take a consumer layout whose lanes own data the collapsed source dim can
// describe, i.e. one contiguous run per lane.

// Here the lanes split dim 2 (2 of 4) as well as dim 3 (4 of 16). Stretching the
// inner dims gives lane_data = [1, 1, 2, 4], so lane 0 owns dim 2 in [0, 2) and
// dim 3 in [0, 4): the result offsets {0, 1, 2, 3} and {16, 17, 18, 19} - two
// runs, 16 apart - whereas the collapsed lane_data = 8 claims the contiguous
// source columns [0, 8). No lane_data fixes this, so the consumer layout is
// rejected and no layout reaches the source of the cast: the load, left without
// a consumer layout, takes the block load's default layout.
gpu.module @test {
  func.func @shape_cast_split_lanes_split_two_dims(%arg0: memref<16x128xbf16>) {
    %0 = xegpu.create_nd_tdesc %arg0 : memref<16x128xbf16> -> !xegpu.tensor_desc<16x128xbf16>
    %1 = xegpu.load_nd %0[0, 0] : !xegpu.tensor_desc<16x128xbf16> -> vector<16x128xbf16>
    // expected-warning@+1 {{Failed to infer source layout for shape_cast; the result layout required by its consumers cannot be collapsed onto the source shape.}}
    %2 = vector.shape_cast %1 : vector<16x128xbf16> to vector<16x2x4x16xbf16>
    %3 = xegpu.convert_layout %2
       <{target_layout = #xegpu.layout<inst_data = [1, 2, 2, 4], lane_layout = [1, 2, 2, 4], lane_data = [1, 1, 1, 1]>}>
       : vector<16x2x4x16xbf16>
    return
  }
}

// -----
// Same requirement one dim out: the consumer asks each lane for 2 elements of
// dim 1, which are 64 elements apart in the result, so the lane's data is not a
// single run of the collapsed source dim either.
gpu.module @test {
  func.func @shape_cast_split_outer_dim_lane_data(%arg0: memref<16x128xbf16>) {
    %0 = xegpu.create_nd_tdesc %arg0 : memref<16x128xbf16> -> !xegpu.tensor_desc<16x128xbf16>
    %1 = xegpu.load_nd %0[0, 0] : !xegpu.tensor_desc<16x128xbf16> -> vector<16x128xbf16>
    // expected-warning@+1 {{Failed to infer source layout for shape_cast; the result layout required by its consumers cannot be collapsed onto the source shape.}}
    %2 = vector.shape_cast %1 : vector<16x128xbf16> to vector<16x2x4x16xbf16>
    %3 = xegpu.convert_layout %2
       <{target_layout = #xegpu.layout<inst_data = [1, 2, 2, 8], lane_layout = [1, 1, 2, 8], lane_data = [1, 2, 1, 1]>}>
       : vector<16x2x4x16xbf16>
    return
  }
}

// -----
// The inst tile has to collapse too: inst_data = [1, 2, 2, 8] takes only 2 of
// the 4 elements of dim 2, so the tile is two 16-element chunks of the source
// row rather than the 32 contiguous elements the collapsed inst_data claims.
gpu.module @test {
  func.func @shape_cast_split_partial_inst_data(%arg0: memref<16x128xbf16>) {
    %0 = xegpu.create_nd_tdesc %arg0 : memref<16x128xbf16> -> !xegpu.tensor_desc<16x128xbf16>
    %1 = xegpu.load_nd %0[0, 0] : !xegpu.tensor_desc<16x128xbf16> -> vector<16x128xbf16>
    // expected-warning@+1 {{Failed to infer source layout for shape_cast; the result layout required by its consumers cannot be collapsed onto the source shape.}}
    %2 = vector.shape_cast %1 : vector<16x128xbf16> to vector<16x2x4x16xbf16>
    %3 = xegpu.convert_layout %2
       <{target_layout = #xegpu.layout<inst_data = [1, 2, 2, 8], lane_layout = [1, 1, 2, 8], lane_data = [1, 1, 1, 1]>}>
       : vector<16x2x4x16xbf16>
    return
  }
}

// -----

gpu.module @test {
  gpu.func @dpas_cd_inst_data_unsupported_n() kernel {
    %a = arith.constant dense<1.0> : vector<16x32xf16>
    %b = arith.constant dense<2.0> : vector<32x32xf16>
    // expected-error@+1 {{Failed to derive DPAS A and B layouts from the specified C/D layout.}}
    %d = xegpu.dpas %a, %b <{layout_cd = #xegpu.layout<inst_data = [4, 32]>}>
      : vector<16x32xf16>, vector<32x32xf16> -> vector<16x32xf32>
    gpu.return
  }
}

// -----

// The A and B layouts are given, but without inst_data.
gpu.module @test {
  gpu.func @dpas_ab_lack_inst_data() kernel {
    %a = arith.constant dense<1.0> : vector<8x16xf16>
    %b = arith.constant dense<2.0> : vector<16x16xf16>
    // expected-error@+1 {{Expected both DPAS A and B layouts to have inst_data, or neither to be given.}}
    %d = xegpu.dpas %a, %b <{layout_a = #xegpu.layout<lane_layout = [1, 16], lane_data = [1, 1]>, layout_b = #xegpu.layout<lane_layout = [1, 16], lane_data = [2, 1]>, layout_cd = #xegpu.layout<inst_data = [8, 16]>}>
      : vector<8x16xf16>, vector<16x16xf16> -> vector<8x16xf32>
    gpu.return
  }
}

// -----
// nvl-p supports scaled DPAS for FP8 operands only.
gpu.module @test [#xevm.target<chip = "nvl-p">] {
  func.func @dpas_mx_fp4_nvl_p(%a: vector<8x64xf4E2M1FN>, %b: vector<64x16xf4E2M1FN>) {
    // expected-error@+1 {{Failed to determine required layouts for DPAS_MX operands.}}
    %0 = xegpu.dpas_mx %a, %b : (vector<8x64xf4E2M1FN>, vector<64x16xf4E2M1FN>) -> vector<8x16xbf16>
    %1 = xegpu.convert_layout %0
       <{target_layout = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>}>
       : vector<8x16xbf16>
    return
  }
}

// -----
// pvc supports DPAS, but not scaled DPAS.
gpu.module @test [#xevm.target<chip = "pvc">] {
  func.func @dpas_mx_fp8_pvc(%a: vector<8x32xf8E5M2>, %b: vector<32x16xf8E5M2>) {
    // expected-error@+1 {{Failed to determine required layouts for DPAS_MX operands.}}
    %0 = xegpu.dpas_mx %a, %b : (vector<8x32xf8E5M2>, vector<32x16xf8E5M2>) -> vector<8x16xbf16>
    %1 = xegpu.convert_layout %0
       <{target_layout = #xegpu.layout<inst_data = [8, 16], lane_layout = [1, 16], lane_data = [1, 1]>}>
       : vector<8x16xbf16>
    return
  }
}

// -----
// Same as @dpas_mx_fp4_nvl_p, with user-provided inst_data.
gpu.module @test [#xevm.target<chip = "nvl-p">] {
  func.func @complete_dpas_mx_fp4_nvl_p(%a: vector<8x64xf4E2M1FN>, %b: vector<64x16xf4E2M1FN>) {
    // expected-error@+1 {{Failed to identify lane layouts for the specified inst_data.}}
    %0 = xegpu.dpas_mx %a, %b <{
        layout_a = #xegpu.layout<inst_data = [8, 64]>,
        layout_b = #xegpu.layout<inst_data = [64, 16]>,
        layout_cd = #xegpu.layout<inst_data = [8, 16]>}>
        : (vector<8x64xf4E2M1FN>, vector<64x16xf4E2M1FN>) -> vector<8x16xbf16>
    return
  }
}

// -----
// Same as @dpas_mx_fp8_pvc, with user-provided inst_data.
gpu.module @test [#xevm.target<chip = "pvc">] {
  func.func @complete_dpas_mx_fp8_pvc(%a: vector<8x32xf8E5M2>, %b: vector<32x16xf8E5M2>) {
    // expected-error@+1 {{Failed to identify lane layouts for the specified inst_data.}}
    %0 = xegpu.dpas_mx %a, %b <{
        layout_a = #xegpu.layout<inst_data = [8, 32]>,
        layout_b = #xegpu.layout<inst_data = [32, 16]>,
        layout_cd = #xegpu.layout<inst_data = [8, 16]>}>
        : (vector<8x32xf8E5M2>, vector<32x16xf8E5M2>) -> vector<8x16xbf16>
    return
  }
}

// -----
// pvc-vg does not support DPAS.
gpu.module @test [#xevm.target<chip = "pvc-vg">] {
  gpu.func @dpas_cd_only_pvc_vg() kernel {
    %a = arith.constant dense<1.0> : vector<8x16xf16>
    %b = arith.constant dense<2.0> : vector<16x16xf16>
    // expected-error@+1 {{Failed to derive DPAS A and B layouts from the specified C/D layout.}}
    %d = xegpu.dpas %a, %b <{layout_cd = #xegpu.layout<inst_data = [8, 16]>}>
      : vector<8x16xf16>, vector<16x16xf16> -> vector<8x16xf32>
    gpu.return
  }
}

// -----
// dpas_mx asks for an f4 B with lane_data = [8, 1], one 4-bit element per row
// per lane. A sub-byte load_nd cannot provide that, so propagation fails.
gpu.module @test {
func.func @dpas_mx_f4e2m1(%arg0: memref<16x1024xf4E2M1FN>, %arg1: memref<1024x32xf4E2M1FN>, %arg2: memref<16x32xbf16>,
    %arg3: memref<16x32xf8E8M0FNU>, %arg4: memref<32x32xf8E8M0FNU>) {
  %c0 = arith.constant 0 : index
  %cst = arith.constant dense<0.000000e+00> : vector<16x32xbf16>
  %0 = xegpu.create_nd_tdesc %arg0 : memref<16x1024xf4E2M1FN> -> !xegpu.tensor_desc<16x1024xf4E2M1FN>
  %1 = xegpu.create_nd_tdesc %arg1 : memref<1024x32xf4E2M1FN> -> !xegpu.tensor_desc<1024x32xf4E2M1FN>
  %2 = xegpu.load_nd %0[0, 0] : !xegpu.tensor_desc<16x1024xf4E2M1FN> -> vector<16x1024xf4E2M1FN>
  // expected-error@+1 {{the consumer layout requires an unsupported load_nd layout: lane_data = 8 on dimension 0, which is not the contiguous dimension 1, is not supported for sub-byte element type 'f4E2M1FN'; use an 8-bit element type instead}}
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
