// RUN: mlir-opt %s --gpu-lower-to-xevm-pipeline="xegpu-op-level=workgroup zebin-chip=cri" -o %t
// RUN-DISABLED: mlir-opt %s --gpu-lower-to-xevm-pipeline="xegpu-op-level=workgroup zebin-chip=cri" | \
// RUN-DISABLED:   mlir-runner --shared-libs=%mlir_levelzero_runtime \
// RUN-DISABLED:     --shared-libs=%mlir_runner_utils --shared-libs=%mlir_c_runner_utils \
// RUN-DISABLED:     --entry-point-result=void
// XFAIL: *
// TODO: Remove XFAIL once workgroup split barriers (#254303), wide-vector
// extract narrowing (#250730), and 32-bit widening of 64-byte block loads
// (#255814) are available on main.

// Persistent 2048x2048x16384 MXFP4 (E2M1) workgroup GEMM using a explicit 6D
// panel-stacked B memref [K/64, 4n, 8k, N/64, 16n, 8k] collapsed to 3D [K/64, 32, 4096] with shape_cast/transpose to logical [K, N].
// The host packs B before launch and verifies the result against an f32
// reference rounded to BF16.

#a_load = #xegpu.layout<sg_layout = [4, 8], sg_data = [64, 128], inst_data = [32, 128]>
#a_dpas = #xegpu.layout<sg_layout = [4, 8], sg_data = [64, 128], inst_data = [8, 64]>
#b_load = #xegpu.layout<sg_layout = [4, 1, 8], sg_data = [2, 32, 128], inst_data = [1, 32, 128]>
#b_dpas = #xegpu.layout<sg_layout = [4, 8], sg_data = [128, 64], inst_data = [64, 16]>
#c = #xegpu.layout<sg_layout = [4, 8], sg_data = [64, 64], inst_data = [8, 16]>
#sa_load = #xegpu.layout<sg_layout = [8, 4], sg_data = [4, 64], order = [0, 1]>
#sb_load = #xegpu.layout<sg_layout = [4, 8], sg_data = [4, 64]>
#sa_dpas = #xegpu.layout<sg_layout = [4, 8], sg_data = [64, 4], inst_data = [8, 2], lane_layout = [8, 1], lane_data = [1, 1]>
#sb_dpas = #xegpu.layout<sg_layout = [4, 8], sg_data = [4, 64], inst_data = [2, 16], lane_layout = [1, 16], lane_data = [1, 1]>
#a_pf = #xegpu.layout<sg_layout = [32, 1], sg_data = [8, 32], inst_data = [8, 32]>
#b_pf = #xegpu.layout<sg_layout = [2, 8], sg_data = [32, 16], inst_data = [32, 16]>
!a_desc = !xegpu.tensor_desc<256x128xf4E2M1FN, #a_load>
!b_desc = !xegpu.tensor_desc<2x32x1024xf4E2M1FN, #b_load>
!sa_desc = !xegpu.tensor_desc<4x256xf8E8M0FNU, #sa_load>
!sb_desc = !xegpu.tensor_desc<4x512xf8E8M0FNU, #sb_load>
!c_desc = !xegpu.tensor_desc<256x512xbf16, #c>
!a_pf_desc = !xegpu.tensor_desc<256x32xi8, #a_pf, #xegpu.block_tdesc_attr<array_length = 2>>
!b_pf_desc = !xegpu.tensor_desc<64x128xi32, #b_pf>

#scale_pf = #xegpu.layout<sg_layout = [1, 1], sg_data = [4, 32], inst_data = [4, 32]>
!scale_pf = !xegpu.tensor_desc<4x32xf8E8M0FNU, #scale_pf, #xegpu.block_tdesc_attr<array_length = 2>>

module @gemm attributes {gpu.container_module} {
  gpu.module @kernel {
    gpu.func @gemm_fp4(%a: memref<2048x16384xf4E2M1FN>, %b6d: memref<256x4x8x32x16x8xf4E2M1FN>, %sa: memref<512x2048xf8E8M0FNU>, %sb: memref<512x2048xf8E8M0FNU>, %c: memref<2048x2048xbf16>) kernel attributes {known_block_size = array<i32: 512, 1, 1>} {
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c2 = arith.constant 2 : index
      %c3 = arith.constant 3 : index
      %c4 = arith.constant 4 : index
      %c7 = arith.constant 7 : index
      %c16 = arith.constant 16 : index
      %c32 = arith.constant 32 : index
      %c64 = arith.constant 64 : index
      %c128 = arith.constant 128 : index
      %c256 = arith.constant 256 : index
      %c512 = arith.constant 512 : index
      %c16384 = arith.constant 16384 : index

      %ad = xegpu.create_nd_tdesc %a : memref<2048x16384xf4E2M1FN> -> !a_desc
      // B is passed with its explicit 6D panel-stacked VNNI shape
      // [K/64, 4n, 8k, N/64, 16n, 8k]. Collapse the contiguous panel rows
      // [4n, 8k] -> 32 and X dims [N/64, 16n, 8k] -> 4096, keeping K/64 as
      // a unit leading dim on 3D load_nd without a separate VNNI dim.
      %b3d = memref.collapse_shape %b6d [[0], [1, 2], [3, 4, 5]] : memref<256x4x8x32x16x8xf4E2M1FN> into memref<256x32x4096xf4E2M1FN>
      %bd = xegpu.create_nd_tdesc %b3d : memref<256x32x4096xf4E2M1FN> -> !b_desc
      %sad = xegpu.create_nd_tdesc %sa : memref<512x2048xf8E8M0FNU> -> !sa_desc
      %sbd = xegpu.create_nd_tdesc %sb : memref<512x2048xf8E8M0FNU> -> !sb_desc
      %cd = xegpu.create_nd_tdesc %c : memref<2048x2048xbf16> -> !c_desc
      %a_addr = memref.extract_aligned_pointer_as_index %a : memref<2048x16384xf4E2M1FN> -> index
      %a_raw = arith.index_castui %a_addr : index to i64
      %apf = xegpu.create_nd_tdesc %a_raw, shape: [2048, 8192], strides: [8192, 1] : i64 -> !a_pf_desc
      %b_addr = memref.extract_aligned_pointer_as_index %b3d : memref<256x32x4096xf4E2M1FN> -> index
      %b_raw = arith.index_castui %b_addr : index to i64
      %bpf = xegpu.create_nd_tdesc %b_raw, shape: [8192, 512], strides: [512, 1] : i64 -> !b_pf_desc

      // Prefetch the compact 64-column scale band for this subgroup.
      %sapf = xegpu.create_nd_tdesc %sa : memref<512x2048xf8E8M0FNU> -> !scale_pf
      %sbpf = xegpu.create_nd_tdesc %sb : memref<512x2048xf8E8M0FNU> -> !scale_pf
      %block = gpu.block_id x
      %sg = gpu.subgroup_id : index
      %prefetch_b = arith.cmpi ult, %sg, %c16 : index
      %sg_m = arith.shrui %sg, %c3 : index
      %sg_n = arith.andi %sg, %c7 : index
      %sa_dx = arith.muli %sg_m, %c64 : index
      %sb_dx = arith.muli %sg_n, %c64 : index

      scf.for %tile = %block to %c32 step %c32 {
        %tm = arith.divui %tile, %c4 : index
        %tn = arith.remui %tile, %c4 : index
        %m = arith.muli %tm, %c256 : index
        %n = arith.muli %tn, %c512 : index
        %nx = arith.shrui %n, %c2 : index
        %sax = arith.addi %m, %sa_dx : index
        %sbx = arith.addi %n, %sb_dx : index

        xegpu.prefetch_nd %apf[%m, %c0] <{layout = #a_pf}> : !a_pf_desc
        scf.if %prefetch_b {
          xegpu.prefetch_nd %bpf[%c0, %nx] <{layout = #b_pf}> : !b_pf_desc
        } {sg_id_range = #xegpu.range<[0, 16]>}
        xegpu.prefetch_nd %sapf[%c0, %sax] <{layout = #scale_pf}> : !scale_pf
        xegpu.prefetch_nd %sbpf[%c0, %sbx] <{layout = #scale_pf}> : !scale_pf
        xegpu.prefetch_nd %apf[%m, %c64] <{layout = #a_pf}> : !a_pf_desc
        scf.if %prefetch_b {
          xegpu.prefetch_nd %bpf[%c64, %nx] <{layout = #b_pf}> : !b_pf_desc
        } {sg_id_range = #xegpu.range<[0, 16]>}
        xegpu.prefetch_nd %sapf[%c4, %sax] <{layout = #scale_pf}> : !scale_pf
        xegpu.prefetch_nd %sbpf[%c4, %sbx] <{layout = #scale_pf}> : !scale_pf

        %zero = arith.constant dense<0.0> : vector<256x512xf32>
        %acc = scf.for %k = %c0 to %c16384 step %c128 iter_args(%prev = %zero) -> vector<256x512xf32> {
          xegpu.barrier_arrive
          %kg = arith.divui %k, %c32 : index
          %ky = arith.shrui %k, %c1 : index
          %n_fp4 = arith.shli %n, %c1 : index
          // B is stored in physical panel-stacked VNNI layout: each 32x128
          // physical panel (logical 64x64) stacks four N16 bands
          // vertically with K8 packed per dword. The shape_cast/transpose
          // maps physical [kp=2, band=4, k/8=8, panel_n=8, lane=16,
          // pack=8] back to logical [K=128, N=512] for dpas_mx. Layout
          // propagation pushes dpas_mx B's VNNI lane_data [8, 1] backward
          // to contiguous [1, 8] on load_nd (widened to a plain 32-bit
          // block read), so these reshapes fold away after blocking and
          // lane distribution without shuffles.
          %bv2d = xegpu.load_nd %bd[%ky, %n_fp4] <{layout = #b_load}> : !b_desc -> vector<64x1024xf4E2M1FN>
          %b6 = vector.shape_cast %bv2d : vector<64x1024xf4E2M1FN> to vector<2x4x8x8x16x8xf4E2M1FN>
          %bt = vector.transpose %b6, [0, 2, 5, 3, 1, 4] : vector<2x4x8x8x16x8xf4E2M1FN> to vector<2x8x8x8x4x16xf4E2M1FN>
          %bv = vector.shape_cast %bt : vector<2x8x8x8x4x16xf4E2M1FN> to vector<128x512xf4E2M1FN>
          %av = xegpu.load_nd %ad[%m, %k] <{layout = #a_load}> : !a_desc -> vector<256x128xf4E2M1FN>
          %sat = xegpu.load_nd %sad[%kg, %m] <{layout = #sa_load}> : !sa_desc -> vector<4x256xf8E8M0FNU>
          %sav = vector.transpose %sat, [1, 0] : vector<4x256xf8E8M0FNU> to vector<256x4xf8E8M0FNU>
          %sbv = xegpu.load_nd %sbd[%kg, %n] <{layout = #sb_load}> : !sb_desc -> vector<4x512xf8E8M0FNU>
          %ahead = arith.addi %k, %c256 : index
          %in_bounds = arith.cmpi ult, %ahead, %c16384 : index
          scf.if %in_bounds {
            %ahead_bytes = arith.shrui %ahead, %c1 : index
            %scale_ky = arith.divui %ahead, %c32 : index
            xegpu.prefetch_nd %apf[%m, %ahead_bytes] <{layout = #a_pf}> : !a_pf_desc
            scf.if %prefetch_b {
              xegpu.prefetch_nd %bpf[%ahead_bytes, %nx] <{layout = #b_pf}> : !b_pf_desc
            } {sg_id_range = #xegpu.range<[0, 16]>}
            xegpu.prefetch_nd %sapf[%scale_ky, %sax] <{layout = #scale_pf}> : !scale_pf
            xegpu.prefetch_nd %sbpf[%scale_ky, %sbx] <{layout = #scale_pf}> : !scale_pf
          }
          %next = xegpu.dpas_mx %av, %bv, %prev scale_a = %sav scale_b = %sbv <{layout_a = #a_dpas, layout_b = #b_dpas, layout_cd = #c, layout_a_scale = #sa_dpas, layout_b_scale = #sb_dpas}> : (vector<256x128xf4E2M1FN>, vector<128x512xf4E2M1FN>, vector<256x512xf32>, vector<256x4xf8E8M0FNU>, vector<4x512xf8E8M0FNU>) -> vector<256x512xf32>
          xegpu.barrier_wait
          scf.yield %next : vector<256x512xf32>
        }
        %out = arith.truncf %acc : vector<256x512xf32> to vector<256x512xbf16>
        xegpu.store_nd %out, %cd[%m, %n] <{layout = #c, l1_hint = #xegpu.cache_hint<write_back>, l3_hint = #xegpu.cache_hint<uncached>}> : vector<256x512xbf16>, !c_desc
      }
      gpu.return
    }
  }

  func.func @test(%a: memref<2048x8192xi8>, %b: memref<8192x512xi32>, %a_scale: memref<512x2048xf8E8M0FNU>, %b_scale: memref<512x2048xf8E8M0FNU>) -> memref<2048x2048xbf16> {
    %one = arith.constant 1 : index
    %grid = arith.constant 32 : index
    %threads = arith.constant 512 : index
    %byte_offset = arith.constant 0 : index
    %buf_a = gpu.alloc() : memref<16777216xi8>
    %dev_a = memref.view %buf_a[%byte_offset][] : memref<16777216xi8> to memref<2048x8192xi8>
    gpu.memcpy %dev_a, %a : memref<2048x8192xi8>, memref<2048x8192xi8>
    %buf_b = gpu.alloc() : memref<16777216xi8>
    %dev_b = memref.view %buf_b[%byte_offset][] : memref<16777216xi8> to memref<8192x512xi32>
    gpu.memcpy %dev_b, %b : memref<8192x512xi32>, memref<8192x512xi32>
    %dev_sa = gpu.alloc() : memref<512x2048xf8E8M0FNU>
    gpu.memcpy %dev_sa, %a_scale : memref<512x2048xf8E8M0FNU>, memref<512x2048xf8E8M0FNU>
    %dev_sb = gpu.alloc() : memref<512x2048xf8E8M0FNU>
    gpu.memcpy %dev_sb, %b_scale : memref<512x2048xf8E8M0FNU>, memref<512x2048xf8E8M0FNU>
    %out = gpu.alloc() : memref<2048x2048xbf16>
    %logical_a = memref.view %buf_a[%byte_offset][] : memref<16777216xi8> to memref<2048x16384xf4E2M1FN>
    %logical_b = memref.view %buf_b[%byte_offset][] : memref<16777216xi8> to memref<256x4x8x32x16x8xf4E2M1FN>
    gpu.launch_func @kernel::@gemm_fp4 blocks in (%grid, %one, %one) threads in (%threads, %one, %one)
      args(%logical_a : memref<2048x16384xf4E2M1FN>, %logical_b : memref<256x4x8x32x16x8xf4E2M1FN>, %dev_sa : memref<512x2048xf8E8M0FNU>, %dev_sb : memref<512x2048xf8E8M0FNU>, %out : memref<2048x2048xbf16>)
    %res = memref.alloc() : memref<2048x2048xbf16>
    gpu.memcpy %res, %out : memref<2048x2048xbf16>, memref<2048x2048xbf16>
    gpu.dealloc %buf_a : memref<16777216xi8>
    gpu.dealloc %buf_b : memref<16777216xi8>
    gpu.dealloc %dev_sa : memref<512x2048xf8E8M0FNU>
    gpu.dealloc %dev_sb : memref<512x2048xf8E8M0FNU>
    gpu.dealloc %out : memref<2048x2048xbf16>
    return %res : memref<2048x2048xbf16>
  }

  // Prepacked FP4 B for regular d32 loads: each K64 x N64 panel is 32 rows x 16 dwords, 8-row slices
  // N0..N3; dword q of a slice holds bytes 4q..4q+3 of the K64 block, i.e. 8 consecutive K nibbles.
  func.func @pack_b(%b: memref<8192x2048xi8>) -> memref<8192x512xi32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    %rows = arith.constant 8192 : index
    %cols = arith.constant 512 : index
    %s8 = arith.constant 8 : i32
    %s16 = arith.constant 16 : i32
    %s24 = arith.constant 24 : i32
    %p = memref.alloc() : memref<8192x512xi32>
    scf.for %y = %c0 to %rows step %c1 {
      %kp = arith.divui %y, %c32 : index
      %r = arith.remui %y, %c32 : index
      %s = arith.divui %r, %c8 : index
      %q = arith.remui %r, %c8 : index
      %t0a = arith.muli %kp, %c32 : index
      %t0b = arith.muli %q, %c4 : index
      %t0 = arith.addi %t0a, %t0b : index
      %t1 = arith.addi %t0, %c1 : index
      %t2 = arith.addi %t0, %c2 : index
      %t3 = arith.addi %t0, %c3 : index
      %nofs = arith.muli %s, %c16 : index
      scf.for %x = %c0 to %cols step %c1 {
        %nb = arith.divui %x, %c16 : index
        %c = arith.remui %x, %c16 : index
        %nbase = arith.muli %nb, %c64 : index
        %n0 = arith.addi %nbase, %nofs : index
        %n = arith.addi %n0, %c : index
        %v0 = memref.load %b[%t0, %n] : memref<8192x2048xi8>
        %v1 = memref.load %b[%t1, %n] : memref<8192x2048xi8>
        %v2 = memref.load %b[%t2, %n] : memref<8192x2048xi8>
        %v3 = memref.load %b[%t3, %n] : memref<8192x2048xi8>
        %w0 = arith.extui %v0 : i8 to i32
        %e1 = arith.extui %v1 : i8 to i32
        %e2 = arith.extui %v2 : i8 to i32
        %e3 = arith.extui %v3 : i8 to i32
        %w1 = arith.shli %e1, %s8 : i32
        %w2 = arith.shli %e2, %s16 : i32
        %w3 = arith.shli %e3, %s24 : i32
        %o1 = arith.ori %w0, %w1 : i32
        %o2 = arith.ori %o1, %w2 : i32
        %word = arith.ori %o2, %w3 : i32
        memref.store %word, %p[%y, %x] : memref<8192x512xi32>
      }
    }
    return %p : memref<8192x512xi32>
  }

  func.func @main() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c8 = arith.constant 8 : index
    %c32 = arith.constant 32 : index
    %cM = arith.constant 2048 : index
    %cN = arith.constant 2048 : index
    %cKh = arith.constant 8192 : index
    %cKs = arith.constant 512 : index
    %c16i8 = arith.constant 16 : i8
    %lut = memref.alloc() : memref<8xf32>
    %l0 = arith.constant 0.0 : f32
    %li0 = arith.constant 0 : index
    memref.store %l0, %lut[%li0] : memref<8xf32>
    %l1 = arith.constant 0.5 : f32
    %li1 = arith.constant 1 : index
    memref.store %l1, %lut[%li1] : memref<8xf32>
    %l2 = arith.constant 1.0 : f32
    %li2 = arith.constant 2 : index
    memref.store %l2, %lut[%li2] : memref<8xf32>
    %l3 = arith.constant 1.5 : f32
    %li3 = arith.constant 3 : index
    memref.store %l3, %lut[%li3] : memref<8xf32>
    %l4 = arith.constant 2.0 : f32
    %li4 = arith.constant 4 : index
    memref.store %l4, %lut[%li4] : memref<8xf32>
    %l5 = arith.constant 3.0 : f32
    %li5 = arith.constant 5 : index
    memref.store %l5, %lut[%li5] : memref<8xf32>
    %l6 = arith.constant 4.0 : f32
    %li6 = arith.constant 6 : index
    memref.store %l6, %lut[%li6] : memref<8xf32>
    %l7 = arith.constant 6.0 : f32
    %li7 = arith.constant 7 : index
    memref.store %l7, %lut[%li7] : memref<8xf32>
    %adiv = memref.alloc() : memref<3xf32>
    %ainv = memref.alloc() : memref<3xf8E8M0FNU>
    %bscf = memref.alloc() : memref<3xf32>
    %bsce = memref.alloc() : memref<3xf8E8M0FNU>
    %ad0 = arith.constant 1.0 : f32
    %ai0 = arith.constant 1.0 : f8E8M0FNU
    %bs0 = arith.constant 0.5 : f32
    %be0 = arith.constant 0.5 : f8E8M0FNU
    memref.store %ad0, %adiv[%li0] : memref<3xf32>
    memref.store %ai0, %ainv[%li0] : memref<3xf8E8M0FNU>
    memref.store %bs0, %bscf[%li0] : memref<3xf32>
    memref.store %be0, %bsce[%li0] : memref<3xf8E8M0FNU>
    %ad1 = arith.constant 2.0 : f32
    %ai1 = arith.constant 0.5 : f8E8M0FNU
    %bs1 = arith.constant 1.0 : f32
    %be1 = arith.constant 1.0 : f8E8M0FNU
    memref.store %ad1, %adiv[%li1] : memref<3xf32>
    memref.store %ai1, %ainv[%li1] : memref<3xf8E8M0FNU>
    memref.store %bs1, %bscf[%li1] : memref<3xf32>
    memref.store %be1, %bsce[%li1] : memref<3xf8E8M0FNU>
    %ad2 = arith.constant 4.0 : f32
    %ai2 = arith.constant 0.25 : f8E8M0FNU
    %bs2 = arith.constant 2.0 : f32
    %be2 = arith.constant 2.0 : f8E8M0FNU
    memref.store %ad2, %adiv[%li2] : memref<3xf32>
    memref.store %ai2, %ainv[%li2] : memref<3xf8E8M0FNU>
    memref.store %bs2, %bscf[%li2] : memref<3xf32>
    memref.store %be2, %bsce[%li2] : memref<3xf8E8M0FNU>
    %A = memref.alloc() : memref<2048x8192xi8>
    %A_f32 = memref.alloc() : memref<2048x16384xf32>
    scf.for %i = %c0 to %cM step %c1 {
      scf.for %mb = %c0 to %cKh step %c1 {
        %k0 = arith.muli %mb, %c2 : index
        %k1 = arith.addi %k0, %c1 : index
        %s0 = arith.addi %i, %k0 : index
        %s1 = arith.addi %i, %k1 : index
        %idx0 = arith.remui %s0, %c8 : index
        %idx1 = arith.remui %s1, %c8 : index
        %lo = arith.index_cast %idx0 : index to i8
        %hi = arith.index_cast %idx1 : index to i8
        %hi4 = arith.muli %hi, %c16i8 : i8
        %byte = arith.ori %lo, %hi4 : i8
        memref.store %byte, %A[%i, %mb] : memref<2048x8192xi8>
        %t = arith.divui %k0, %c32 : index
        %ti = arith.addi %t, %i : index
        %fam = arith.remui %ti, %c3 : index
        %d = memref.load %adiv[%fam] : memref<3xf32>
        %v0 = memref.load %lut[%idx0] : memref<8xf32>
        %v1 = memref.load %lut[%idx1] : memref<8xf32>
        %a0 = arith.divf %v0, %d : f32
        %a1 = arith.divf %v1, %d : f32
        memref.store %a0, %A_f32[%i, %k0] : memref<2048x16384xf32>
        memref.store %a1, %A_f32[%i, %k1] : memref<2048x16384xf32>
      }
    }
    %B = memref.alloc() : memref<8192x2048xi8>
    %B_f32 = memref.alloc() : memref<16384x2048xf32>
    scf.for %mb = %c0 to %cKh step %c1 {
      scf.for %j = %c0 to %cN step %c1 {
        %k0 = arith.muli %mb, %c2 : index
        %k1 = arith.addi %k0, %c1 : index
        %s0 = arith.addi %j, %k0 : index
        %s1 = arith.addi %j, %k1 : index
        %idx0 = arith.remui %s0, %c8 : index
        %idx1 = arith.remui %s1, %c8 : index
        %lo = arith.index_cast %idx0 : index to i8
        %hi = arith.index_cast %idx1 : index to i8
        %hi4 = arith.muli %hi, %c16i8 : i8
        %byte = arith.ori %lo, %hi4 : i8
        memref.store %byte, %B[%mb, %j] : memref<8192x2048xi8>
        %t = arith.divui %k0, %c32 : index
        %ts = arith.addi %t, %j : index
        %sidx = arith.remui %ts, %c3 : index
        %sv = memref.load %bscf[%sidx] : memref<3xf32>
        %v0 = memref.load %lut[%idx0] : memref<8xf32>
        %v1 = memref.load %lut[%idx1] : memref<8xf32>
        %b0 = arith.mulf %v0, %sv : f32
        %b1 = arith.mulf %v1, %sv : f32
        memref.store %b0, %B_f32[%k0, %j] : memref<16384x2048xf32>
        memref.store %b1, %B_f32[%k1, %j] : memref<16384x2048xf32>
      }
    }
    %A_scale = memref.alloc() : memref<512x2048xf8E8M0FNU>
    scf.for %t = %c0 to %cKs step %c1 {
      scf.for %i = %c0 to %cM step %c1 {
        %ti = arith.addi %t, %i : index
        %fam = arith.remui %ti, %c3 : index
        %sv = memref.load %ainv[%fam] : memref<3xf8E8M0FNU>
        memref.store %sv, %A_scale[%t, %i] : memref<512x2048xf8E8M0FNU>
      }
    }
    %B_scale = memref.alloc() : memref<512x2048xf8E8M0FNU>
    scf.for %t = %c0 to %cKs step %c1 {
      scf.for %j = %c0 to %cN step %c1 {
        %ts = arith.addi %t, %j : index
        %sidx = arith.remui %ts, %c3 : index
        %sv = memref.load %bsce[%sidx] : memref<3xf8E8M0FNU>
        memref.store %sv, %B_scale[%t, %j] : memref<512x2048xf8E8M0FNU>
      }
    }
    %C_ref = memref.alloc() : memref<2048x2048xbf16>
    call @gemm_ref(%A_f32, %B_f32, %C_ref) : (memref<2048x16384xf32>, memref<16384x2048xf32>, memref<2048x2048xbf16>) -> ()
    %Bp = call @pack_b(%B) : (memref<8192x2048xi8>) -> memref<8192x512xi32>
    %C_res = call @test(%A, %Bp, %A_scale, %B_scale) : (memref<2048x8192xi8>, memref<8192x512xi32>, memref<512x2048xf8E8M0FNU>, memref<512x2048xf8E8M0FNU>) -> memref<2048x2048xbf16>
    %diff = call @verify_bf16(%C_res, %C_ref) : (memref<2048x2048xbf16>, memref<2048x2048xbf16>) -> i64
    %zero_count = arith.constant 0 : i64
    %matches = arith.cmpi eq, %diff, %zero_count : i64
    cf.assert %matches, "persistent GEMM result mismatch"
    memref.dealloc %A : memref<2048x8192xi8>
    memref.dealloc %A_f32 : memref<2048x16384xf32>
    memref.dealloc %B : memref<8192x2048xi8>
    memref.dealloc %B_f32 : memref<16384x2048xf32>
    memref.dealloc %Bp : memref<8192x512xi32>
    memref.dealloc %A_scale : memref<512x2048xf8E8M0FNU>
    memref.dealloc %B_scale : memref<512x2048xf8E8M0FNU>
    memref.dealloc %C_ref : memref<2048x2048xbf16>
    memref.dealloc %C_res : memref<2048x2048xbf16>
    return
  }

  func.func @verify_bf16(%actual: memref<2048x2048xbf16>, %expected: memref<2048x2048xbf16>) -> i64 {
    %lo = arith.constant 0 : index
    %m_hi = arith.constant 2048 : index
    %n_hi = arith.constant 2048 : index
    %step = arith.constant 1 : index
    %zero = arith.constant 0 : i64
    %count = scf.for %i = %lo to %m_hi step %step iter_args(%rows = %zero) -> (i64) {
      %row = scf.for %j = %lo to %n_hi step %step iter_args(%cols = %rows) -> (i64) {
        %a = memref.load %actual[%i, %j] : memref<2048x2048xbf16>
        %e = memref.load %expected[%i, %j] : memref<2048x2048xbf16>
        %ab = arith.bitcast %a : bf16 to i16
        %eb = arith.bitcast %e : bf16 to i16
        %ne = arith.cmpi ne, %ab, %eb : i16
        %inc = arith.extui %ne : i1 to i64
        %sum = arith.addi %cols, %inc : i64
        scf.yield %sum : i64
      }
      scf.yield %row : i64
    }
    return %count : i64
  }

  func.func @gemm_ref(%A: memref<2048x16384xf32>, %B: memref<16384x2048xf32>, %C: memref<2048x2048xbf16>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c24 = arith.constant 24 : index
    %cK = arith.constant 16384 : index
    %cM = arith.constant 2048 : index
    %cN = arith.constant 2048 : index
    %zero = arith.constant 0.0 : f32
    %tab = memref.alloc() : memref<24x24xf32>
    scf.for %i = %c0 to %c24 step %c1 {
      scf.for %j = %c0 to %c24 step %c1 {
        %acc = scf.for %k = %c0 to %cK step %c1 iter_args(%sum = %zero) -> (f32) {
          %a = memref.load %A[%i, %k] : memref<2048x16384xf32>
          %b = memref.load %B[%k, %j] : memref<16384x2048xf32>
          %p = arith.mulf %a, %b : f32
          %s = arith.addf %sum, %p : f32
          scf.yield %s : f32
        }
        memref.store %acc, %tab[%i, %j] : memref<24x24xf32>
      }
    }
    scf.for %i = %c0 to %cM step %c1 {
      %im = arith.remui %i, %c24 : index
      scf.for %j = %c0 to %cN step %c1 {
        %jm = arith.remui %j, %c24 : index
        %v = memref.load %tab[%im, %jm] : memref<24x24xf32>
        %r = arith.truncf %v : f32 to bf16
        memref.store %r, %C[%i, %j] : memref<2048x2048xbf16>
      }
    }
    memref.dealloc %tab : memref<24x24xf32>
    return
  }
}
