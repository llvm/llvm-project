// RUN: mlir-opt -int-range-optimizations %s | FileCheck %s
// RUN: mlir-opt -arith-unsigned-when-equivalent %s | FileCheck %s --check-prefix=UWE
gpu.module @module{
    gpu.func @kernel_1() kernel {
        %tidx = nvvm.read.ptx.sreg.tid.x range <i32, 0, 32> : i32
        %tidy = nvvm.read.ptx.sreg.tid.y range <i32, 0, 128> : i32
        %tidz = nvvm.read.ptx.sreg.tid.z range <i32, 0, 4> : i32
        %cidx = nvvm.read.ptx.sreg.cluster.ctaid.x : i32 // unspecified range
        %cond = ub.poison : i1
        %c64 = arith.constant 64 : i32
        
        %1 = arith.cmpi sgt, %tidx, %c64 : i32
        scf.if %1 {
            gpu.printf "threadidx"
        }
        %2 = arith.cmpi sgt, %tidy, %c64 : i32
        scf.if %2 {
            gpu.printf "threadidy"
        }
        %3 = arith.cmpi sgt, %tidz, %c64 : i32
        scf.if %3 {
            gpu.printf "threadidz"
        }
        %4 = arith.select %cond, %cidx, %c64 : i32
        gpu.printf "ctaidx", %4 : i32

        gpu.return
    }
}

// CHECK-LABEL: gpu.func @kernel_1
// CHECK: %[[false:.+]] = arith.constant false
// CHECK: %[[c64_i32:.+]] = arith.constant 64 : i32
// CHECK: %[[S0:.+]] = nvvm.read.ptx.sreg.tid.y range <i32, 0, 128> : i32
// CHECK: scf.if %[[false]] {
// CHECK: gpu.printf "threadidx"
// CHECK: %[[S1:.+]] = arith.cmpi sgt, %[[S0]], %[[c64_i32]] : i32
// CHECK: scf.if %[[S1]] {
// CHECK: gpu.printf "threadidy"
// CHECK: scf.if %[[false]] {
// CHECK: gpu.printf "threadidz"
// CHECK: arith.select

// The exclusive upper bound is not part of either the signed or unsigned range.
// CHECK-LABEL: func.func @exclusive_upper_bound
// CHECK: %[[TRUE:.*]] = arith.constant true
// CHECK: return %[[TRUE]], %[[TRUE]] : i1, i1
func.func @exclusive_upper_bound() -> (i1, i1) {
  %tid = nvvm.read.ptx.sreg.tid.x range <i32, 0, 32> : i32
  %c32 = arith.constant 32 : i32
  %signed = arith.cmpi slt, %tid, %c32 : i32
  %unsigned = arith.cmpi ult, %tid, %c32 : i32
  return %signed, %unsigned : i1, i1
}

// [1, 0x80000000) contains only positive signed i32 values. In particular,
// the exclusive upper bound must not become a negative signed maximum.
// CHECK-LABEL: func.func @positive_grid_dim
// CHECK: %[[FALSE:.*]] = arith.constant false
// CHECK: return %[[FALSE]] : i1
func.func @positive_grid_dim() -> i1 {
  %grid = nvvm.read.ptx.sreg.nctaid.x range <i32, 1, -2147483648> : i32
  %zero = arith.constant 0 : i32
  %negative = arith.cmpi slt, %grid, %zero : i32
  return %negative : i1
}

// CHECK-LABEL: func.func @singleton_range
// CHECK: %[[ONE:.*]] = arith.constant 1 : i32
// CHECK: return %[[ONE]] : i32
func.func @singleton_range() -> i32 {
  %dim = nvvm.read.ptx.sreg.ntid.y range <i32, 1, 2> : i32
  return %dim : i32
}

// This interval wraps in unsigned order but has signed bounds [-4, 3].
// CHECK-LABEL: func.func @unsigned_wrapped_range
// CHECK: %[[TRUE:.*]] = arith.constant true
// CHECK: %[[FOUR:.*]] = arith.constant 4 : i32
// CHECK: %[[ID:.*]] = nvvm.read.ptx.sreg.ctaid.x range <i32, -4, 4> : i32
// CHECK: %[[UNSIGNED:.*]] = arith.cmpi ult, %[[ID]], %[[FOUR]] : i32
// CHECK: return %[[TRUE]], %[[TRUE]], %[[UNSIGNED]] : i1, i1, i1
func.func @unsigned_wrapped_range() -> (i1, i1, i1) {
  %id = nvvm.read.ptx.sreg.ctaid.x range <i32, -4, 4> : i32
  %lower = arith.constant -4 : i32
  %upper = arith.constant 4 : i32
  %signed_lower = arith.cmpi sge, %id, %lower : i32
  %signed_upper = arith.cmpi slt, %id, %upper : i32
  %unsigned = arith.cmpi ult, %id, %upper : i32
  return %signed_lower, %signed_upper, %unsigned : i1, i1, i1
}

// This interval crosses the sign bit. Its unsigned bounds are narrow, but
// neither sign can be excluded from its signed interpretation.
// CHECK-LABEL: func.func @signed_wrapped_range
// CHECK: %[[TRUE:.*]] = arith.constant true
// CHECK: %[[ZERO:.*]] = arith.constant 0 : i32
// CHECK: %[[ID:.*]] = nvvm.read.ptx.sreg.ctaid.x range <i32, 2147483646, -2147483646> : i32
// CHECK: %[[NEGATIVE:.*]] = arith.cmpi slt, %[[ID]], %[[ZERO]] : i32
// CHECK: return %[[TRUE]], %[[TRUE]], %[[NEGATIVE]] : i1, i1, i1
func.func @signed_wrapped_range() -> (i1, i1, i1) {
  %id = nvvm.read.ptx.sreg.ctaid.x range <i32, 2147483646, -2147483646> : i32
  %lower = arith.constant 2147483646 : i32
  %upper = arith.constant -2147483646 : i32
  %zero = arith.constant 0 : i32
  %unsigned_lower = arith.cmpi uge, %id, %lower : i32
  %unsigned_upper = arith.cmpi ult, %id, %upper : i32
  %negative = arith.cmpi slt, %id, %zero : i32
  return %unsigned_lower, %unsigned_upper, %negative : i1, i1, i1
}

// A full range must not be mistaken for the constant -1.
// CHECK-LABEL: func.func @full_range
// CHECK: %[[ZERO:.*]] = arith.constant 0 : i32
// CHECK: %[[ID:.*]] = nvvm.read.ptx.sreg.ctaid.x range <i32, -1, -1> : i32
// CHECK: %[[NEGATIVE:.*]] = arith.cmpi slt, %[[ID]], %[[ZERO]] : i32
// CHECK: return %[[NEGATIVE]] : i1
func.func @full_range() -> i1 {
  %id = nvvm.read.ptx.sreg.ctaid.x range <i32, -1, -1> : i32
  %zero = arith.constant 0 : i32
  %negative = arith.cmpi slt, %id, %zero : i32
  return %negative : i1
}

// Empty sets have no ConstantIntRanges representation. Inference falls back
// to the maximum range rather than constructing inconsistent signed bounds.
// CHECK-LABEL: func.func @empty_range
// CHECK: %[[ZERO:.*]] = arith.constant 0 : i32
// CHECK: %[[ID:.*]] = nvvm.read.ptx.sreg.ctaid.x range <i32, 0, 0> : i32
// CHECK: %[[NEGATIVE:.*]] = arith.cmpi slt, %[[ID]], %[[ZERO]] : i32
// CHECK: return %[[NEGATIVE]] : i1
func.func @empty_range() -> i1 {
  %id = nvvm.read.ptx.sreg.ctaid.x range <i32, 0, 0> : i32
  %zero = arith.constant 0 : i32
  %negative = arith.cmpi slt, %id, %zero : i32
  return %negative : i1
}

// Default intrinsic range for laneid is [0, 32), which allows signed->unsigned
// conversion and constant folding without an explicit range attribute.
// CHECK-LABEL: func.func @default_laneid
// CHECK-DAG: %[[TRUE:.*]] = arith.constant true
// CHECK-DAG: %[[C31:.*]] = arith.constant 31 : i32
// CHECK: %[[LANE:.*]] = nvvm.read.ptx.sreg.laneid : i32
// CHECK: %[[LT31:.*]] = arith.cmpi slt, %[[LANE]], %[[C31]] : i32
// CHECK: return %[[TRUE]], %[[TRUE]], %[[LT31]] : i1, i1, i1
// UWE-LABEL: func.func @default_laneid
// UWE: arith.cmpi ult
// UWE: arith.cmpi ult
// UWE: arith.cmpi ult
func.func @default_laneid() -> (i1, i1, i1) {
  %lane = nvvm.read.ptx.sreg.laneid : i32
  %c31 = arith.constant 31 : i32
  %c32 = arith.constant 32 : i32
  %c64 = arith.constant 64 : i32
  %lt64 = arith.cmpi slt, %lane, %c64 : i32
  %lt32 = arith.cmpi slt, %lane, %c32 : i32
  %lt31 = arith.cmpi slt, %lane, %c31 : i32
  return %lt64, %lt32, %lt31 : i1, i1, i1
}

// Explicit range attributes take precedence over the intrinsic default range.
// CHECK-LABEL: func.func @explicit_narrower_laneid
// CHECK: %[[TRUE:.*]] = arith.constant true
// CHECK: return %[[TRUE]] : i1
func.func @explicit_narrower_laneid() -> i1 {
  %lane = nvvm.read.ptx.sreg.laneid range <i32, 0, 16> : i32
  %c16 = arith.constant 16 : i32
  %lt16 = arith.cmpi slt, %lane, %c16 : i32
  return %lt16 : i1
}

// CHECK-LABEL: func.func @default_warpsize
// CHECK: %[[C32:.*]] = arith.constant 32 : i32
// CHECK: return %[[C32]] : i32
func.func @default_warpsize() -> i32 {
  %ws = nvvm.read.ptx.sreg.warpsize : i32
  return %ws : i32
}

// CHECK-LABEL: func.func @default_thread_and_block_dims
// CHECK: %[[TRUE:.*]] = arith.constant true
// CHECK: return %[[TRUE]], %[[TRUE]], %[[TRUE]], %[[TRUE]], %[[TRUE]], %[[TRUE]], %[[TRUE]], %[[TRUE]], %[[TRUE]] : i1, i1, i1, i1, i1, i1, i1, i1, i1
func.func @default_thread_and_block_dims() -> (i1, i1, i1, i1, i1, i1, i1, i1, i1) {
  %c1 = arith.constant 1 : i32
  %c64 = arith.constant 64 : i32
  %c65 = arith.constant 65 : i32
  %c1024 = arith.constant 1024 : i32
  %c1025 = arith.constant 1025 : i32
  %tx = nvvm.read.ptx.sreg.tid.x : i32
  %ty = nvvm.read.ptx.sreg.tid.y : i32
  %tz = nvvm.read.ptx.sreg.tid.z : i32
  %nx = nvvm.read.ptx.sreg.ntid.x : i32
  %ny = nvvm.read.ptx.sreg.ntid.y : i32
  %nz = nvvm.read.ptx.sreg.ntid.z : i32
  %r0 = arith.cmpi slt, %tx, %c1024 : i32
  %r1 = arith.cmpi slt, %ty, %c1024 : i32
  %r2 = arith.cmpi slt, %tz, %c64 : i32
  %r3 = arith.cmpi sge, %nx, %c1 : i32
  %r4 = arith.cmpi slt, %nx, %c1025 : i32
  %r5 = arith.cmpi sge, %ny, %c1 : i32
  %r6 = arith.cmpi slt, %ny, %c1025 : i32
  %r7 = arith.cmpi sge, %nz, %c1 : i32
  %r8 = arith.cmpi slt, %nz, %c65 : i32
  return %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8 : i1, i1, i1, i1, i1, i1, i1, i1, i1
}

// CHECK-LABEL: func.func @default_grid_and_cluster_ids
// CHECK: %[[TRUE:.*]] = arith.constant true
// CHECK: return %[[TRUE]], %[[TRUE]], %[[TRUE]], %[[TRUE]], %[[TRUE]], %[[TRUE]], %[[TRUE]], %[[TRUE]], %[[TRUE]], %[[TRUE]], %[[TRUE]], %[[TRUE]] : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
// UWE-LABEL: func.func @default_grid_and_cluster_ids
// UWE: arith.cmpi uge
// UWE: arith.cmpi ult
// UWE: arith.cmpi ult
// UWE: arith.cmpi uge
// UWE: arith.cmpi ult
// UWE: arith.cmpi ult
// UWE: arith.cmpi uge
// UWE: arith.cmpi ult
// UWE: arith.cmpi ult
// UWE: arith.cmpi uge
// UWE: arith.cmpi ult
// UWE: arith.cmpi ult
func.func @default_grid_and_cluster_ids() -> (i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c65535 = arith.constant 65535 : i32
  %c65536 = arith.constant 65536 : i32
  %c2147483647 = arith.constant 2147483647 : i32

  %cx = nvvm.read.ptx.sreg.ctaid.x : i32
  %cy = nvvm.read.ptx.sreg.ctaid.y : i32
  %cz = nvvm.read.ptx.sreg.ctaid.z : i32
  %ncx = nvvm.read.ptx.sreg.nctaid.x : i32
  %ncy = nvvm.read.ptx.sreg.nctaid.y : i32
  %ncz = nvvm.read.ptx.sreg.nctaid.z : i32
  %clx = nvvm.read.ptx.sreg.clusterid.x : i32
  %cly = nvvm.read.ptx.sreg.clusterid.y : i32
  %clz = nvvm.read.ptx.sreg.clusterid.z : i32
  %nclx = nvvm.read.ptx.sreg.nclusterid.x : i32
  %ncly = nvvm.read.ptx.sreg.nclusterid.y : i32
  %nclz = nvvm.read.ptx.sreg.nclusterid.z : i32
  %ccx = nvvm.read.ptx.sreg.cluster.ctaid.x : i32
  %ccy = nvvm.read.ptx.sreg.cluster.ctaid.y : i32
  %ccz = nvvm.read.ptx.sreg.cluster.ctaid.z : i32
  %nccx = nvvm.read.ptx.sreg.cluster.nctaid.x : i32
  %nccy = nvvm.read.ptx.sreg.cluster.nctaid.y : i32
  %nccz = nvvm.read.ptx.sreg.cluster.nctaid.z : i32

  %a0 = arith.cmpi sge, %cx, %c0 : i32
  %a1 = arith.cmpi slt, %cy, %c65535 : i32
  %a2 = arith.cmpi slt, %cz, %c65535 : i32
  %a3 = arith.cmpi sge, %ncx, %c1 : i32
  %a4 = arith.cmpi slt, %ncy, %c65536 : i32
  %a5 = arith.cmpi slt, %ncz, %c65536 : i32
  %a6 = arith.cmpi sge, %clx, %c0 : i32
  %a7 = arith.cmpi slt, %cly, %c65535 : i32
  %a8 = arith.cmpi slt, %clz, %c65535 : i32
  %a9 = arith.cmpi sge, %nclx, %c1 : i32
  %a10 = arith.cmpi slt, %ncly, %c65536 : i32
  %a11 = arith.cmpi slt, %nclz, %c65536 : i32
  %a12 = arith.cmpi sge, %ccx, %c0 : i32
  %a13 = arith.cmpi slt, %ccy, %c65535 : i32
  %a14 = arith.cmpi slt, %ccz, %c65535 : i32
  %a15 = arith.cmpi sge, %nccx, %c1 : i32
  %a16 = arith.cmpi slt, %nccy, %c65536 : i32
  %a17 = arith.cmpi slt, %nccz, %c65536 : i32
  %b0 = arith.andi %a0, %a12 : i1
  %b1 = arith.andi %a1, %a13 : i1
  %b2 = arith.andi %a2, %a14 : i1
  %b3 = arith.andi %a3, %a15 : i1
  %b4 = arith.andi %a4, %a16 : i1
  %b5 = arith.andi %a5, %a17 : i1
  %x0 = arith.cmpi slt, %cx, %c2147483647 : i32
  %x1 = arith.cmpi slt, %ccx, %c2147483647 : i32
  %b6 = arith.andi %x0, %x1 : i1
  %b7 = arith.andi %a6, %a7 : i1
  %b8 = arith.andi %a8, %a9 : i1
  %b9 = arith.andi %a10, %a11 : i1
  %x2 = arith.cmpi slt, %clx, %c2147483647 : i32
  %x3 = arith.cmpi sge, %nccy, %c1 : i32
  %b10 = arith.andi %x2, %x3 : i1
  %b11 = arith.cmpi sge, %nccz, %c1 : i32
  return %b0, %b1, %b2, %b3, %b4, %b5, %b6, %b7, %b8, %b9, %b10, %b11 : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
}

// CHECK-LABEL: func.func @default_cluster_ctarank
// CHECK: %[[TRUE:.*]] = arith.constant true
// CHECK: return %[[TRUE]], %[[TRUE]], %[[TRUE]] : i1, i1, i1
func.func @default_cluster_ctarank() -> (i1, i1, i1) {
  %c1 = arith.constant 1 : i32
  %c256 = arith.constant 256 : i32
  %c257 = arith.constant 257 : i32
  %rank = nvvm.read.ptx.sreg.cluster.ctarank : i32
  %nrank = nvvm.read.ptx.sreg.cluster.nctarank : i32
  %r0 = arith.cmpi slt, %rank, %c256 : i32
  %r1 = arith.cmpi sge, %nrank, %c1 : i32
  %r2 = arith.cmpi slt, %nrank, %c257 : i32
  return %r0, %r1, %r2 : i1, i1, i1
}

// Registers without known intrinsic return ranges keep the full i32 range.
// CHECK-LABEL: func.func @no_default_range
// CHECK: arith.cmpi sge
// UWE-LABEL: func.func @no_default_range
// UWE: arith.cmpi sge
func.func @no_default_range() -> i1 {
  %zero = arith.constant 0 : i32
  %warp = nvvm.read.ptx.sreg.warpid : i32
  %ge0 = arith.cmpi sge, %warp, %zero : i32
  return %ge0 : i1
}
