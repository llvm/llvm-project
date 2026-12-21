// RUN: mlir-opt %s --gpu-lower-to-xevm-pipeline="xegpu-op-level=workgroup zebin-chip=cri" -o %t
// RUN-DISABLED: mlir-opt %s --gpu-lower-to-xevm-pipeline="xegpu-op-level=workgroup zebin-chip=cri" | \
// RUN-DISABLED:   mlir-runner --shared-libs=%mlir_levelzero_runtime \
// RUN-DISABLED:     --shared-libs=%mlir_runner_utils --shared-libs=%mlir_c_runner_utils \
// RUN-DISABLED:     --entry-point-result=void
// XFAIL: *
// TODO: Remove XFAIL once workgroup split barriers (#254303) and prepacked B
// lowering (see below) are available on main.
// Prepacked B: #250310 and its FP8 follow-up.

// Persistent 2048x2048x8192 MXFP8 (E5M2) workgroup GEMM.
// The host packs B before launch and verifies the result against an f32
// reference rounded to BF16.

#a_load = #xegpu.layout<sg_layout = [4, 8], sg_data = [64, 64], inst_data = [32, 64]>
#a_dpas = #xegpu.layout<sg_layout = [4, 8], sg_data = [64, 64], inst_data = [8, 32]>
#b_load = #xegpu.layout<sg_layout = [4, 8], sg_data = [64, 64], inst_data = [32, 64]>
#b_dpas = #xegpu.layout<sg_layout = [4, 8], sg_data = [64, 64], inst_data = [32, 16]>
#c = #xegpu.layout<sg_layout = [4, 8], sg_data = [64, 64], inst_data = [8, 16]>
#sa_load = #xegpu.layout<sg_layout = [8, 4], sg_data = [2, 64], order = [0, 1]>
#sb_load = #xegpu.layout<sg_layout = [4, 8], sg_data = [2, 64]>
#sa_dpas = #xegpu.layout<sg_layout = [4, 8], sg_data = [64, 2], inst_data = [8, 1], lane_layout = [8, 1], lane_data = [1, 1]>
#sb_dpas = #xegpu.layout<sg_layout = [4, 8], sg_data = [2, 64], inst_data = [1, 16], lane_layout = [1, 16], lane_data = [1, 1]>
#a_pf = #xegpu.layout<sg_layout = [32, 1], sg_data = [8, 32], inst_data = [8, 32]>
#b_pf = #xegpu.layout<sg_layout = [2, 8], sg_data = [32, 16], inst_data = [32, 16]>
!a_desc = !xegpu.tensor_desc<256x64xf8E5M2, #a_load>
!b_desc = !xegpu.tensor_desc<64x512xf8E5M2, #b_load, #xegpu.block_tdesc_attr<prepacked_vnni = true>>
!sa_desc = !xegpu.tensor_desc<2x256xf8E8M0FNU, #sa_load>
!sb_desc = !xegpu.tensor_desc<2x512xf8E8M0FNU, #sb_load>
!c_desc = !xegpu.tensor_desc<256x512xbf16, #c>
!a_pf_desc = !xegpu.tensor_desc<256x32xf8E5M2, #a_pf, #xegpu.block_tdesc_attr<array_length = 2>>
!b_pf_desc = !xegpu.tensor_desc<64x128xi32, #b_pf>

#scale_pf = #xegpu.layout<sg_layout = [1, 1], sg_data = [2, 32], inst_data = [2, 32]>
!scale_pf = !xegpu.tensor_desc<2x32xf8E8M0FNU, #scale_pf, #xegpu.block_tdesc_attr<array_length = 2>>

module @gemm attributes {gpu.container_module} {
  gpu.module @kernel {



    gpu.func @gemm_mxfp(%a: memref<2048x8192xf8E5M2>, %b: memref<8192x2048xf8E5M2>, %sa: memref<256x2048xf8E8M0FNU>, %sb: memref<256x2048xf8E8M0FNU>, %c: memref<2048x2048xbf16>) kernel attributes {known_block_size = array<i32: 512, 1, 1>} {
      %c0 = arith.constant 0 : index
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
      %c8192 = arith.constant 8192 : index
      %i0 = arith.constant 0 : i32
      %i256 = arith.constant 256 : i32
      %i2 = arith.constant 2 : i32
      %i8 = arith.constant 8 : i32
      %i16 = arith.constant 16 : i32
      %i512 = arith.constant 512 : i32
      %i1024 = arith.constant 1024 : i32
      %i2048 = arith.constant 2048 : i32

      %ad = xegpu.create_nd_tdesc %a : memref<2048x8192xf8E5M2> -> !a_desc
      %bd = xegpu.create_nd_tdesc %b : memref<8192x2048xf8E5M2> -> !b_desc
      %sad = xegpu.create_nd_tdesc %sa : memref<256x2048xf8E8M0FNU> -> !sa_desc
      %sbd = xegpu.create_nd_tdesc %sb : memref<256x2048xf8E8M0FNU> -> !sb_desc
      %cd = xegpu.create_nd_tdesc %c : memref<2048x2048xbf16> -> !c_desc
      %apf = xegpu.create_nd_tdesc %a : memref<2048x8192xf8E5M2> -> !a_pf_desc
      %b_addr = memref.extract_aligned_pointer_as_index %b : memref<8192x2048xf8E5M2> -> index
      %b_raw = arith.index_castui %b_addr : index to i64
      %bpf = xegpu.create_nd_tdesc %b_raw, shape: [8192, 512], strides: [512, 1] : i64 -> !b_pf_desc

      // Prefetch the compact 64-column scale band for this subgroup.
      %sapf = xegpu.create_nd_tdesc %sa : memref<256x2048xf8E8M0FNU> -> !scale_pf
      %sbpf = xegpu.create_nd_tdesc %sb : memref<256x2048xf8E8M0FNU> -> !scale_pf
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
        %sax32 = arith.index_cast %sax : index to i32
        %sbx32 = arith.index_cast %sbx : index to i32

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
        xegpu.prefetch_nd %sapf[%c2, %sax] <{layout = #scale_pf}> : !scale_pf
        xegpu.prefetch_nd %sbpf[%c2, %sbx] <{layout = #scale_pf}> : !scale_pf

        %zero = arith.constant dense<0.0> : vector<256x512xf32>
        %acc = scf.for %k = %c0 to %c8192 step %c64 iter_args(%prev = %zero) -> vector<256x512xf32> {
          xegpu.barrier_arrive
          %kg = arith.divui %k, %c32 : index
          %sat = xegpu.load_nd %sad[%kg, %m] <{layout = #sa_load}> : !sa_desc -> vector<2x256xf8E8M0FNU>
          %sav = vector.transpose %sat, [1, 0] : vector<2x256xf8E8M0FNU> to vector<256x2xf8E8M0FNU>
          %sbv = xegpu.load_nd %sbd[%kg, %n] <{layout = #sb_load}> : !sb_desc -> vector<2x512xf8E8M0FNU>
          %bv = xegpu.load_nd %bd[%k, %n] <{layout = #b_load}> : !b_desc -> vector<64x512xf8E5M2>
          %av = xegpu.load_nd %ad[%m, %k] <{layout = #a_load}> : !a_desc -> vector<256x64xf8E5M2>
          %ahead = arith.addi %k, %c128 : index
          %in_bounds = arith.cmpi ult, %ahead, %c8192 : index
          scf.if %in_bounds {
            %scale_ky = arith.divui %ahead, %c32 : index
            %say32 = arith.index_cast %scale_ky : index to i32
            %sby32 = arith.index_cast %scale_ky : index to i32
            xegpu.prefetch_nd %apf[%m, %ahead] <{layout = #a_pf}> : !a_pf_desc
            scf.if %prefetch_b {
              xegpu.prefetch_nd %bpf[%ahead, %nx] <{layout = #b_pf}> : !b_pf_desc
            } {sg_id_range = #xegpu.range<[0, 16]>}
            xegpu.prefetch_nd %sapf[%scale_ky, %sax] <{layout = #scale_pf}> : !scale_pf
            xegpu.prefetch_nd %sbpf[%scale_ky, %sbx] <{layout = #scale_pf}> : !scale_pf
          }
          %next = xegpu.dpas_mx %av, %bv, %prev scale_a = %sav scale_b = %sbv <{layout_a = #a_dpas, layout_b = #b_dpas, layout_cd = #c, layout_a_scale = #sa_dpas, layout_b_scale = #sb_dpas}> : (vector<256x64xf8E5M2>, vector<64x512xf8E5M2>, vector<256x512xf32>, vector<256x2xf8E8M0FNU>, vector<2x512xf8E8M0FNU>) -> vector<256x512xf32>
          xegpu.barrier_wait
          scf.yield %next : vector<256x512xf32>
        }
        %out = arith.truncf %acc : vector<256x512xf32> to vector<256x512xbf16>
        xegpu.store_nd %out, %cd[%m, %n] <{layout = #c, l1_hint = #xegpu.cache_hint<write_back>, l3_hint = #xegpu.cache_hint<uncached>}> : vector<256x512xbf16>, !c_desc
      }
      gpu.return
    }
  }

  func.func @test(%a: memref<2048x8192xf8E5M2>, %b: memref<8192x2048xf8E5M2>, %a_scale: memref<256x2048xf8E8M0FNU>, %b_scale: memref<256x2048xf8E8M0FNU>) -> memref<2048x2048xbf16> {
    %one = arith.constant 1 : index
    %grid = arith.constant 32 : index
    %threads = arith.constant 512 : index
    %dev_a = gpu.alloc() : memref<2048x8192xf8E5M2>
    gpu.memcpy %dev_a, %a : memref<2048x8192xf8E5M2>, memref<2048x8192xf8E5M2>
    %dev_b = gpu.alloc() : memref<8192x2048xf8E5M2>
    gpu.memcpy %dev_b, %b : memref<8192x2048xf8E5M2>, memref<8192x2048xf8E5M2>
    %dev_a_scale = gpu.alloc() : memref<256x2048xf8E8M0FNU>
    gpu.memcpy %dev_a_scale, %a_scale : memref<256x2048xf8E8M0FNU>, memref<256x2048xf8E8M0FNU>
    %dev_b_scale = gpu.alloc() : memref<256x2048xf8E8M0FNU>
    gpu.memcpy %dev_b_scale, %b_scale : memref<256x2048xf8E8M0FNU>, memref<256x2048xf8E8M0FNU>
    %out = gpu.alloc() : memref<2048x2048xbf16>
    gpu.launch_func @kernel::@gemm_mxfp blocks in (%grid, %one, %one) threads in (%threads, %one, %one)
      args(%dev_a : memref<2048x8192xf8E5M2>, %dev_b : memref<8192x2048xf8E5M2>, %dev_a_scale : memref<256x2048xf8E8M0FNU>, %dev_b_scale : memref<256x2048xf8E8M0FNU>, %out : memref<2048x2048xbf16>)
    %res = memref.alloc() : memref<2048x2048xbf16>
    gpu.memcpy %res, %out : memref<2048x2048xbf16>, memref<2048x2048xbf16>
    gpu.dealloc %dev_a : memref<2048x8192xf8E5M2>
    gpu.dealloc %dev_b : memref<8192x2048xf8E5M2>
    gpu.dealloc %dev_a_scale : memref<256x2048xf8E8M0FNU>
    gpu.dealloc %dev_b_scale : memref<256x2048xf8E8M0FNU>
    gpu.dealloc %out : memref<2048x2048xbf16>
    return %res : memref<2048x2048xbf16>
  }

  // Prepacked B for regular d32 loads: each K32 x N64 panel is 32 rows x 16 dwords,
  // 8-row slices N0..N3; each dword holds 4 consecutive K bytes, lowest K in the low byte.
  func.func @pack_b(%b: memref<8192x2048xf8E5M2>) -> memref<8192x2048xf8E5M2> {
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
    %p = memref.alloc() : memref<8192x2048xf8E5M2>
    scf.for %y = %c0 to %rows step %c1 {
      %kb = arith.divui %y, %c32 : index
      %r = arith.remui %y, %c32 : index
      %s = arith.divui %r, %c8 : index
      %kq = arith.remui %r, %c8 : index
      %kbase = arith.muli %kb, %c32 : index
      %kofs = arith.muli %kq, %c4 : index
      %k0 = arith.addi %kbase, %kofs : index
      %k1 = arith.addi %k0, %c1 : index
      %k2 = arith.addi %k0, %c2 : index
      %k3 = arith.addi %k0, %c3 : index
      %nofs = arith.muli %s, %c16 : index
      scf.for %x = %c0 to %cols step %c1 {
        %nb = arith.divui %x, %c16 : index
        %c = arith.remui %x, %c16 : index
        %nbase = arith.muli %nb, %c64 : index
        %n0 = arith.addi %nbase, %nofs : index
        %n = arith.addi %n0, %c : index
        %v0 = memref.load %b[%k0, %n] : memref<8192x2048xf8E5M2>
        %v1 = memref.load %b[%k1, %n] : memref<8192x2048xf8E5M2>
        %v2 = memref.load %b[%k2, %n] : memref<8192x2048xf8E5M2>
        %v3 = memref.load %b[%k3, %n] : memref<8192x2048xf8E5M2>
        %x0 = arith.muli %x, %c4 : index
        %x1 = arith.addi %x0, %c1 : index
        %x2 = arith.addi %x0, %c2 : index
        %x3 = arith.addi %x0, %c3 : index
        memref.store %v0, %p[%y, %x0] : memref<8192x2048xf8E5M2>
        memref.store %v1, %p[%y, %x1] : memref<8192x2048xf8E5M2>
        memref.store %v2, %p[%y, %x2] : memref<8192x2048xf8E5M2>
        memref.store %v3, %p[%y, %x3] : memref<8192x2048xf8E5M2>
      }
    }
    return %p : memref<8192x2048xf8E5M2>
  }

  func.func @main() {

    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 256 : index
    %c4K = arith.constant 8192 : index
    %cM = arith.constant 2048 : index
    %cN = arith.constant 2048 : index

    // The 8 magnitudes e2m1 can represent. They are exact in f8E5M2, bf16 and
    // f32 as well, so the fp4, fp8 and bf16 tests share one input set and one
    // reference result.
    %lut = memref.alloc() : memref<8xf32>
    %lut8 = memref.alloc() : memref<8xf8E5M2>
    %i1 = arith.constant 1 : index
    %i2 = arith.constant 2 : index
    %i3 = arith.constant 3 : index
    %i4 = arith.constant 4 : index
    %i5 = arith.constant 5 : index
    %i6 = arith.constant 6 : index
    %i7 = arith.constant 7 : index
    %f0 = arith.constant 0.0 : f32
    %f1 = arith.constant 0.5 : f32
    %f2 = arith.constant 1.0 : f32
    %f3 = arith.constant 1.5 : f32
    %f4 = arith.constant 2.0 : f32
    %f5 = arith.constant 3.0 : f32
    %f6 = arith.constant 4.0 : f32
    %f7 = arith.constant 6.0 : f32
    memref.store %f0, %lut[%c0] : memref<8xf32>
    memref.store %f1, %lut[%i1] : memref<8xf32>
    memref.store %f2, %lut[%i2] : memref<8xf32>
    memref.store %f3, %lut[%i3] : memref<8xf32>
    memref.store %f4, %lut[%i4] : memref<8xf32>
    memref.store %f5, %lut[%i5] : memref<8xf32>
    memref.store %f6, %lut[%i6] : memref<8xf32>
    memref.store %f7, %lut[%i7] : memref<8xf32>
    %e0 = arith.constant 0.0 : f8E5M2
    %e1 = arith.constant 0.5 : f8E5M2
    %e2 = arith.constant 1.0 : f8E5M2
    %e3 = arith.constant 1.5 : f8E5M2
    %e4 = arith.constant 2.0 : f8E5M2
    %e5 = arith.constant 3.0 : f8E5M2
    %e6 = arith.constant 4.0 : f8E5M2
    %e7 = arith.constant 6.0 : f8E5M2
    memref.store %e0, %lut8[%c0] : memref<8xf8E5M2>
    memref.store %e1, %lut8[%i1] : memref<8xf8E5M2>
    memref.store %e2, %lut8[%i2] : memref<8xf8E5M2>
    memref.store %e3, %lut8[%i3] : memref<8xf8E5M2>
    memref.store %e4, %lut8[%i4] : memref<8xf8E5M2>
    memref.store %e5, %lut8[%i5] : memref<8xf8E5M2>
    memref.store %e6, %lut8[%i6] : memref<8xf8E5M2>
    memref.store %e7, %lut8[%i7] : memref<8xf8E5M2>

    %c8 = arith.constant 8 : index

    // f32 shadows of A and B, filled from the same loop that writes the device
    // operands, so the reference cannot drift from what the kernel is given.
    %A_f32 = memref.alloc() : memref<2048x8192xf32>
    %B_f32 = memref.alloc() : memref<8192x2048xf32>

    // A's per-K-block divisor and B's per-K-block scale, three of each and all
    // powers of two. The stored operands hold the unscaled values; the scales
    // passed to dpas_mx reproduce the shared input set.
    %adiv = memref.alloc() : memref<3xf32>
    %ainv = memref.alloc() : memref<3xf8E8M0FNU>
    %bsc = memref.alloc() : memref<3xf32>
    %bsce = memref.alloc() : memref<3xf8E8M0FNU>
    %ad0 = arith.constant 1.0 : f32
    %ad1 = arith.constant 2.0 : f32
    %ad2 = arith.constant 4.0 : f32
    memref.store %ad0, %adiv[%c0] : memref<3xf32>
    memref.store %ad1, %adiv[%i1] : memref<3xf32>
    memref.store %ad2, %adiv[%i2] : memref<3xf32>
    %ai0 = arith.constant 1.0 : f8E8M0FNU
    %ai1 = arith.constant 0.5 : f8E8M0FNU
    %ai2 = arith.constant 0.25 : f8E8M0FNU
    memref.store %ai0, %ainv[%c0] : memref<3xf8E8M0FNU>
    memref.store %ai1, %ainv[%i1] : memref<3xf8E8M0FNU>
    memref.store %ai2, %ainv[%i2] : memref<3xf8E8M0FNU>
    %bs0 = arith.constant 0.5 : f32
    %bs1 = arith.constant 1.0 : f32
    %bs2 = arith.constant 2.0 : f32
    memref.store %bs0, %bsc[%c0] : memref<3xf32>
    memref.store %bs1, %bsc[%i1] : memref<3xf32>
    memref.store %bs2, %bsc[%i2] : memref<3xf32>
    %be0 = arith.constant 0.5 : f8E8M0FNU
    %be1 = arith.constant 1.0 : f8E8M0FNU
    %be2 = arith.constant 2.0 : f8E8M0FNU
    memref.store %be0, %bsce[%c0] : memref<3xf8E8M0FNU>
    memref.store %be1, %bsce[%i1] : memref<3xf8E8M0FNU>
    memref.store %be2, %bsce[%i2] : memref<3xf8E8M0FNU>
    %c3 = arith.constant 3 : index
    %c32 = arith.constant 32 : index

    %A = memref.alloc() : memref<2048x8192xf8E5M2>
    scf.for %i = %c0 to %cM step %c1 {
      scf.for %k = %c0 to %c4K step %c1 {
        // The divisor depends on the row as well as the K block. Held constant
        // along M, as it was, a permutation of scale A across M would not change
        // the result - and M is the direction scale A's layout distributes. All
        // tests sharing this input set keep the row dependence so they stay
        // comparable.
        %t = arith.divui %k, %c32 : index
        %ti = arith.addi %t, %i : index
        %fam = arith.remui %ti, %c3 : index
        %ik = arith.addi %i, %k : index
        %idx = arith.remui %ik, %c8 : index
        %v8 = memref.load %lut8[%idx] : memref<8xf8E5M2>
        %v = memref.load %lut[%idx] : memref<8xf32>
        %d = memref.load %adiv[%fam] : memref<3xf32>
        %a = arith.divf %v, %d : f32
        memref.store %v8, %A[%i, %k] : memref<2048x8192xf8E5M2>
        memref.store %a, %A_f32[%i, %k] : memref<2048x8192xf32>
      }
    }

    %B = memref.alloc() : memref<8192x2048xf8E5M2>
    scf.for %k = %c0 to %c4K step %c1 {
      %t = arith.divui %k, %c32 : index
      scf.for %j = %c0 to %cN step %c1 {
        %jk = arith.addi %j, %k : index
        %idx = arith.remui %jk, %c8 : index
        %v8 = memref.load %lut8[%idx] : memref<8xf8E5M2>
        %v = memref.load %lut[%idx] : memref<8xf32>
        %ts = arith.addi %t, %j : index
        %sidx = arith.remui %ts, %c3 : index
        %sv = memref.load %bsc[%sidx] : memref<3xf32>
        %b = arith.mulf %v, %sv : f32
        memref.store %v8, %B[%k, %j] : memref<8192x2048xf8E5M2>
        memref.store %b, %B_f32[%k, %j] : memref<8192x2048xf32>
      }
    }

    // Natural scale bytes: ainv[(K/32 block + row) % 3].
    %A_scale = memref.alloc() : memref<256x2048xf8E8M0FNU>
    scf.for %t = %c0 to %c128 step %c1 {
      scf.for %i = %c0 to %cM step %c1 {
        %ti = arith.addi %t, %i : index
        %fam = arith.remui %ti, %c3 : index
        %sv = memref.load %ainv[%fam] : memref<3xf8E8M0FNU>
        memref.store %sv, %A_scale[%t, %i] : memref<256x2048xf8E8M0FNU>
      }
    }

    %B_scale = memref.alloc() : memref<256x2048xf8E8M0FNU>
    scf.for %t = %c0 to %c128 step %c1 {
      scf.for %j = %c0 to %cN step %c1 {
        %ts = arith.addi %t, %j : index
        %sidx = arith.remui %ts, %c3 : index
        %sv = memref.load %bsce[%sidx] : memref<3xf8E8M0FNU>
        memref.store %sv, %B_scale[%t, %j] : memref<256x2048xf8E8M0FNU>
      }
    }

    // Reference GEMM on the host, over the f32 shadows of the same operands.
    // All products are nonnegative multiples of 1/32. Across the 24x24
    // output families, the 96-K-period LUT/scale proof gives at most
    // 1880736 units of 1/32, below 2^24, at K=8192.
    // Every subset sum is therefore exact in f32, in any summation order.
    %C_ref = memref.alloc() : memref<2048x2048xbf16>
    call @gemm_ref(%A_f32, %B_f32, %C_ref) : (memref<2048x8192xf32>, memref<8192x2048xf32>, memref<2048x2048xbf16>) -> ()

    %Bp = call @pack_b(%B) : (memref<8192x2048xf8E5M2>) -> memref<8192x2048xf8E5M2>
    %C_res = call @test(%A, %Bp, %A_scale, %B_scale) : (memref<2048x8192xf8E5M2>, memref<8192x2048xf8E5M2>, memref<256x2048xf8E8M0FNU>, memref<256x2048xf8E8M0FNU>) -> memref<2048x2048xbf16>
    %diff = call @verify_bf16(%C_res, %C_ref) : (memref<2048x2048xbf16>, memref<2048x2048xbf16>) -> i64
    %zero_count = arith.constant 0 : i64
    %matches = arith.cmpi eq, %diff, %zero_count : i64
    cf.assert %matches, "persistent GEMM result mismatch"

    memref.dealloc %A : memref<2048x8192xf8E5M2>
    memref.dealloc %B : memref<8192x2048xf8E5M2>
    memref.dealloc %Bp : memref<8192x2048xf8E5M2>
    memref.dealloc %A_scale : memref<256x2048xf8E8M0FNU>
    memref.dealloc %B_scale : memref<256x2048xf8E8M0FNU>
    memref.dealloc %C_res : memref<2048x2048xbf16>
    memref.dealloc %C_ref : memref<2048x2048xbf16>
    memref.dealloc %A_f32 : memref<2048x8192xf32>
    memref.dealloc %B_f32 : memref<8192x2048xf32>
    memref.dealloc %lut : memref<8xf32>
    memref.dealloc %lut8 : memref<8xf8E5M2>
    memref.dealloc %adiv : memref<3xf32>
    memref.dealloc %ainv : memref<3xf8E8M0FNU>
    memref.dealloc %bsc : memref<3xf32>
    memref.dealloc %bsce : memref<3xf8E8M0FNU>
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

  // LUT indices repeat every 8 rows/columns and scale families every 3.
  // Compute all 24x24 distinct outputs with the original full-K accumulation.
  func.func @gemm_ref(%A: memref<2048x8192xf32>, %B: memref<8192x2048xf32>,
                      %C: memref<2048x2048xbf16>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c24 = arith.constant 24 : index
    %c4K = arith.constant 8192 : index
    %cM = arith.constant 2048 : index
    %cN = arith.constant 2048 : index
    %zero = arith.constant 0.0 : f32
    %table = memref.alloc() : memref<24x24xf32>
    scf.for %i = %c0 to %c24 step %c1 {
      scf.for %j = %c0 to %c24 step %c1 {
        %acc = scf.for %k = %c0 to %c4K step %c1
            iter_args(%sum = %zero) -> (f32) {
          %a = memref.load %A[%i, %k] : memref<2048x8192xf32>
          %b = memref.load %B[%k, %j] : memref<8192x2048xf32>
          %p = arith.mulf %a, %b : f32
          %s = arith.addf %sum, %p : f32
          scf.yield %s : f32
        }
        memref.store %acc, %table[%i, %j] : memref<24x24xf32>
      }
    }
    scf.for %i = %c0 to %cM step %c1 {
      %ri = arith.remui %i, %c24 : index
      scf.for %j = %c0 to %cN step %c1 {
        %rj = arith.remui %j, %c24 : index
        %v = memref.load %table[%ri, %rj] : memref<24x24xf32>
        %rounded = arith.truncf %v : f32 to bf16
        memref.store %rounded, %C[%i, %j] : memref<2048x2048xbf16>
      }
    }
    memref.dealloc %table : memref<24x24xf32>
    return
  }

}
