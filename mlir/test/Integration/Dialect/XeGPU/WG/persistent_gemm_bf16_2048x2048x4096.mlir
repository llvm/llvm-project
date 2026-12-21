// RUN: mlir-opt %s --gpu-lower-to-xevm-pipeline="xegpu-op-level=workgroup zebin-chip=cri" -o %t
// RUN-DISABLED: mlir-opt %s --gpu-lower-to-xevm-pipeline="xegpu-op-level=workgroup zebin-chip=cri" | \
// RUN-DISABLED:   mlir-runner --shared-libs=%mlir_levelzero_runtime \
// RUN-DISABLED:     --shared-libs=%mlir_runner_utils --shared-libs=%mlir_c_runner_utils \
// RUN-DISABLED:     --entry-point-result=void
// XFAIL: *
// TODO: Remove XFAIL once workgroup split barriers (#254303) and prepacked B
// lowering (see below) are available on main.
// Prepacked B: #250310.

// Persistent 2048x2048x4096 BF16 workgroup GEMM.
// The host packs B before launch and verifies the result against an f32
// reference rounded to BF16.

#a_load = #xegpu.layout<sg_layout = [4, 8], sg_data = [64, 32], inst_data = [32, 32]>
#a_dpas = #xegpu.layout<sg_layout = [4, 8], sg_data = [64, 32], inst_data = [8, 16]>
#b_load = #xegpu.layout<sg_layout = [4, 8], sg_data = [32, 64], inst_data = [32, 32]>
#b_dpas = #xegpu.layout<sg_layout = [4, 8], sg_data = [32, 64], inst_data = [16, 16]>
#c = #xegpu.layout<sg_layout = [4, 8], sg_data = [64, 64], inst_data = [8, 16]>
#a_pf = #xegpu.layout<sg_layout = [32, 1], sg_data = [8, 32], inst_data = [8, 32]>
#b_pf = #xegpu.layout<sg_layout = [1, 16], sg_data = [32, 16], inst_data = [32, 16]>
!a_desc = !xegpu.tensor_desc<256x32xbf16, #a_load>
!b_desc = !xegpu.tensor_desc<32x512xbf16, #b_load, #xegpu.block_tdesc_attr<prepacked_vnni = true>>
!c_desc = !xegpu.tensor_desc<256x512xbf16, #c>
!a_pf_desc = !xegpu.tensor_desc<256x32xbf16, #a_pf>
!b_pf_desc = !xegpu.tensor_desc<32x256xi32, #b_pf>

module @gemm attributes {gpu.container_module} {
  gpu.module @kernel {



    gpu.func @gemm_bf16(%a: memref<2048x4096xbf16>, %b: memref<4096x2048xbf16>, %c: memref<2048x2048xbf16>) kernel attributes {known_block_size = array<i32: 512, 1, 1>} {
      %i0 = arith.constant 0 : i32
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c4 = arith.constant 4 : index
      %c16 = arith.constant 16 : index
      %c32 = arith.constant 32 : index
      %c64 = arith.constant 64 : index
      %c256 = arith.constant 256 : index
      %c512 = arith.constant 512 : index
      %c4096 = arith.constant 4096 : index

      %ad = xegpu.create_nd_tdesc %a : memref<2048x4096xbf16> -> !a_desc
      %bd = xegpu.create_nd_tdesc %b : memref<4096x2048xbf16> -> !b_desc
      %cd = xegpu.create_nd_tdesc %c : memref<2048x2048xbf16> -> !c_desc
      %apf = xegpu.create_nd_tdesc %a : memref<2048x4096xbf16> -> !a_pf_desc
      // A separate descriptor addresses the same packed bytes in physical dwords.
      %b_aligned = memref.extract_aligned_pointer_as_index %b : memref<4096x2048xbf16> -> index
      %b_ptr = arith.index_cast %b_aligned : index to i64
      %bpf = xegpu.create_nd_tdesc %b_ptr, shape: [4096, 1024], strides: [1024, 1] : i64 -> !b_pf_desc
      %block = gpu.block_id x
      %sg = gpu.subgroup_id : index
      %prefetch_b = arith.cmpi ult, %sg, %c16 : index

      // N-fast order over 8 x 4 workgroup tiles, with a stride of 32.
      scf.for %tile = %block to %c32 step %c32 {
        %tm = arith.divui %tile, %c4 : index
        %tn = arith.remui %tile, %c4 : index
        %m = arith.muli %tm, %c256 : index
        %n = arith.muli %tn, %c512 : index
        %nx = arith.shrui %n, %c1 : index
        xegpu.prefetch_nd %apf[%m, %c0] <{layout = #a_pf}> : !a_pf_desc
        scf.if %prefetch_b {
          xegpu.prefetch_nd %bpf[%c0, %nx] <{layout = #b_pf}> : !b_pf_desc
        } {sg_id_range = #xegpu.range<[0, 16]>}
        xegpu.prefetch_nd %apf[%m, %c32] <{layout = #a_pf}> : !a_pf_desc
        scf.if %prefetch_b {
          xegpu.prefetch_nd %bpf[%c32, %nx] <{layout = #b_pf}> : !b_pf_desc
        } {sg_id_range = #xegpu.range<[0, 16]>}

        %zero = arith.constant dense<0.0> : vector<256x512xf32>
        %acc = scf.for %k = %c0 to %c4096 step %c32 iter_args(%prev = %zero) -> vector<256x512xf32> {
          xegpu.barrier_arrive
          %av = xegpu.load_nd %ad[%m, %k] <{layout = #a_load}> : !a_desc -> vector<256x32xbf16>
          %bv = xegpu.load_nd %bd[%k, %n] <{layout = #b_load}> : !b_desc -> vector<32x512xbf16>
          %ahead = arith.addi %k, %c64 : index
          %in_bounds = arith.cmpi ult, %ahead, %c4096 : index
          scf.if %in_bounds {
            xegpu.prefetch_nd %apf[%m, %ahead] <{layout = #a_pf}> : !a_pf_desc
            scf.if %prefetch_b {
              xegpu.prefetch_nd %bpf[%ahead, %nx] <{layout = #b_pf}> : !b_pf_desc
            } {sg_id_range = #xegpu.range<[0, 16]>}
          }
          %next = xegpu.dpas %av, %bv, %prev <{layout_a = #a_dpas, layout_b = #b_dpas, layout_cd = #c}> : vector<256x32xbf16>, vector<32x512xbf16>, vector<256x512xf32> -> vector<256x512xf32>
          xegpu.barrier_wait
          scf.yield %next : vector<256x512xf32>
        }
        %out = arith.truncf %acc : vector<256x512xf32> to vector<256x512xbf16>
        xegpu.store_nd %out, %cd[%m, %n] <{layout = #c}> : vector<256x512xbf16>, !c_desc
      }
      gpu.return
    }
  }

  func.func @test(%a: memref<2048x4096xbf16>, %b: memref<4096x2048xbf16>) -> memref<2048x2048xbf16> {
    %one = arith.constant 1 : index
    %grid = arith.constant 32 : index
    %threads = arith.constant 512 : index
    %dev_a = gpu.alloc() : memref<2048x4096xbf16>
    %dev_b = gpu.alloc() : memref<4096x2048xbf16>
    %dev_c = gpu.alloc() : memref<2048x2048xbf16>
    gpu.memcpy %dev_a, %a : memref<2048x4096xbf16>, memref<2048x4096xbf16>
    gpu.memcpy %dev_b, %b : memref<4096x2048xbf16>, memref<4096x2048xbf16>
    gpu.launch_func @kernel::@gemm_bf16 blocks in (%grid, %one, %one) threads in (%threads, %one, %one)
      args(%dev_a : memref<2048x4096xbf16>, %dev_b : memref<4096x2048xbf16>, %dev_c : memref<2048x2048xbf16>)
    %res = memref.alloc() : memref<2048x2048xbf16>
    gpu.memcpy %res, %dev_c : memref<2048x2048xbf16>, memref<2048x2048xbf16>
    gpu.dealloc %dev_a : memref<2048x4096xbf16>
    gpu.dealloc %dev_b : memref<4096x2048xbf16>
    gpu.dealloc %dev_c : memref<2048x2048xbf16>
    return %res : memref<2048x2048xbf16>
  }

  // Each N32/K32 panel is four 8x16 dword slices: N0/K0, N0/K1, N1/K0, N1/K1.
  func.func @pack_b(%b: memref<4096x2048xbf16>) -> memref<4096x2048xbf16> {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %half = arith.constant 16 : index
    %panel = arith.constant 32 : index
    %rows = arith.constant 4096 : index
    %cols = arith.constant 1024 : index
    %packed = memref.alloc() : memref<4096x2048xbf16>
    scf.for %y = %zero to %rows step %one {
      %panel_y = arith.divui %y, %panel : index
      %base_k = arith.muli %panel_y, %panel : index
      %panel_row = arith.remui %y, %panel : index
      %n_half = arith.divui %panel_row, %half : index
      %k_pair = arith.remui %panel_row, %half : index
      %k_delta = arith.muli %k_pair, %two : index
      %k0 = arith.addi %base_k, %k_delta : index
      %k1 = arith.addi %k0, %one : index
      %n_delta = arith.muli %n_half, %half : index
      scf.for %x = %zero to %cols step %one {
        %panel_x = arith.divui %x, %half : index
        %base_n = arith.muli %panel_x, %panel : index
        %col = arith.remui %x, %half : index
        %n0 = arith.addi %base_n, %col : index
        %n = arith.addi %n0, %n_delta : index
        %even = memref.load %b[%k0, %n] : memref<4096x2048xbf16>
        %odd = memref.load %b[%k1, %n] : memref<4096x2048xbf16>
        %x0 = arith.muli %x, %two : index
        %x1 = arith.addi %x0, %one : index
        memref.store %even, %packed[%y, %x0] : memref<4096x2048xbf16>
        memref.store %odd, %packed[%y, %x1] : memref<4096x2048xbf16>
      }
    }
    return %packed : memref<4096x2048xbf16>
  }

  func.func @main() {

    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %m_bound = arith.constant 2048 : index
    %n_bound = arith.constant 2048 : index
    %c4K = arith.constant 4096 : index

    // Input values are shared with the MX variants. A carries a per-K-block
    // divisor and B a per-K-block scale, both powers of two, so the formats that
    // quantize can realise the same values with their own scales: for A the
    // divisor is what the MX rule derives from the block's amax, and for B the
    // scale is passed in. bf16 has no scales, so it stores the values directly.
    //
    // bf16 needs no block scales of its own. It takes the same values because
    // this test is the unquantized comparison point: only operands that match
    // the quantized tests element for element make the results comparable.
    %lut = memref.alloc() : memref<8xf32>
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

    // A divisors and B scales, three of each, cycling per K block of 32.
    %adiv = memref.alloc() : memref<3xf32>
    %bsc = memref.alloc() : memref<3xf32>
    memref.store %f2, %adiv[%c0] : memref<3xf32>
    memref.store %f4, %adiv[%i1] : memref<3xf32>
    memref.store %f6, %adiv[%i2] : memref<3xf32>
    memref.store %f1, %bsc[%c0] : memref<3xf32>
    memref.store %f2, %bsc[%i1] : memref<3xf32>
    memref.store %f4, %bsc[%i2] : memref<3xf32>

    %c8 = arith.constant 8 : index
    %c3 = arith.constant 3 : index
    %c32 = arith.constant 32 : index

    // f32 shadows of A and B, filled from the same loop that writes the device
    // operands, so the reference cannot drift from what the kernel is given.
    // They are f32 rather than bf16 because the device accumulates in f32: a
    // bf16 reference would round each of the 4096 accumulations into an 8 bit
    // mantissa and force a tolerance, where in f32 the sum below is exact.
    %A_f32 = memref.alloc() : memref<2048x4096xf32>
    %B_f32 = memref.alloc() : memref<4096x2048xf32>

    %A = memref.alloc() : memref<2048x4096xbf16>
    scf.for %i = %c0 to %m_bound step %c1 {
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
        %v = memref.load %lut[%idx] : memref<8xf32>
        %d = memref.load %adiv[%fam] : memref<3xf32>
        %a = arith.divf %v, %d : f32
        %ab = arith.truncf %a : f32 to bf16
        memref.store %ab, %A[%i, %k] : memref<2048x4096xbf16>
        memref.store %a, %A_f32[%i, %k] : memref<2048x4096xf32>
      }
    }

    %B = memref.alloc() : memref<4096x2048xbf16>
    scf.for %k = %c0 to %c4K step %c1 {
      %t = arith.divui %k, %c32 : index
      scf.for %j = %c0 to %n_bound step %c1 {
        %jk = arith.addi %j, %k : index
        %idx = arith.remui %jk, %c8 : index
        %v = memref.load %lut[%idx] : memref<8xf32>
        %ts = arith.addi %t, %j : index
        %sidx = arith.remui %ts, %c3 : index
        %s = memref.load %bsc[%sidx] : memref<3xf32>
        %b = arith.mulf %v, %s : f32
        %bb = arith.truncf %b : f32 to bf16
        memref.store %bb, %B[%k, %j] : memref<4096x2048xbf16>
        memref.store %b, %B_f32[%k, %j] : memref<4096x2048xf32>
      }
    }

    // Reference GEMM on the host, over the f32 shadows of the same operands.
    // Every product is a multiple of 1/32 and 32 times every sum is below
    // 2^24, so the f32 accumulation is exact and independent of summation
    // order. Round once at writeback and compare BF16 bits.
    %C_ref = memref.alloc() : memref<2048x2048xbf16>
    call @gemm_ref(%A_f32, %B_f32, %C_ref) : (memref<2048x4096xf32>, memref<4096x2048xf32>, memref<2048x2048xbf16>) -> ()

    %B_packed = call @pack_b(%B) : (memref<4096x2048xbf16>) -> memref<4096x2048xbf16>
    %C_res = call @test(%A, %B_packed) : (memref<2048x4096xbf16>, memref<4096x2048xbf16>) -> memref<2048x2048xbf16>
    memref.dealloc %B_packed : memref<4096x2048xbf16>
    %diff = call @verify_bf16(%C_res, %C_ref) : (memref<2048x2048xbf16>, memref<2048x2048xbf16>) -> i64
    %zero_count = arith.constant 0 : i64
    %matches = arith.cmpi eq, %diff, %zero_count : i64
    cf.assert %matches, "persistent GEMM result mismatch"

    memref.dealloc %A : memref<2048x4096xbf16>
    memref.dealloc %B : memref<4096x2048xbf16>
    memref.dealloc %A_f32 : memref<2048x4096xf32>
    memref.dealloc %B_f32 : memref<4096x2048xf32>
    memref.dealloc %lut : memref<8xf32>
    memref.dealloc %adiv : memref<3xf32>
    memref.dealloc %bsc : memref<3xf32>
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



  // Rows and columns repeat with period lcm(8, 3) = 24. Preserve the
  // original full-K f32 summation, then replicate its 24x24 result table.
  func.func @gemm_ref(%A: memref<2048x4096xf32>, %B: memref<4096x2048xf32>,
                      %C: memref<2048x2048xbf16>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %m_bound = arith.constant 2048 : index
    %n_bound = arith.constant 2048 : index
    %c24 = arith.constant 24 : index
    %c4K = arith.constant 4096 : index
    %zero = arith.constant 0.0 : f32
    %tab = memref.alloc() : memref<24x24xf32>
    scf.for %i = %c0 to %c24 step %c1 {
      scf.for %j = %c0 to %c24 step %c1 {
        %acc = scf.for %k = %c0 to %c4K step %c1
            iter_args(%sum = %zero) -> (f32) {
          %a = memref.load %A[%i, %k] : memref<2048x4096xf32>
          %b = memref.load %B[%k, %j] : memref<4096x2048xf32>
          %p = arith.mulf %a, %b : f32
          %s = arith.addf %sum, %p : f32
          scf.yield %s : f32
        }
        memref.store %acc, %tab[%i, %j] : memref<24x24xf32>
      }
    }
    scf.for %i = %c0 to %m_bound step %c1 {
      %im = arith.remui %i, %c24 : index
      scf.for %j = %c0 to %n_bound step %c1 {
        %jm = arith.remui %j, %c24 : index
        %value = memref.load %tab[%im, %jm] : memref<24x24xf32>
        %rounded = arith.truncf %value : f32 to bf16
        memref.store %rounded, %C[%i, %j] : memref<2048x2048xbf16>
      }
    }
    memref.dealloc %tab : memref<24x24xf32>
    return
  }

}
