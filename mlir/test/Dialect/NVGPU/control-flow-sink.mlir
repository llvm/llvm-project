// RUN: mlir-opt %s -control-flow-sink | FileCheck %s

// Warp-level MMA operations require all threads of the warp to execute them
// together. Sinking them into a conditionally executed region changes the set
// of participating threads, so they must stay outside.

// CHECK-LABEL: func.func @mma_sync_not_sunk
// CHECK-NEXT: %[[D:.*]] = nvgpu.mma.sync
// CHECK-NEXT: %[[R:.*]] = scf.if
func.func @mma_sync_not_sunk(%cond: i1, %a: vector<4x2xf16>,
                             %b: vector<2x2xf16>, %c: vector<2x2xf16>)
    -> vector<2x2xf16> {
  %d = nvgpu.mma.sync (%a, %b, %c) mmaShape = [16, 8, 16] :
      (vector<4x2xf16>, vector<2x2xf16>, vector<2x2xf16>) -> vector<2x2xf16>
  %r = scf.if %cond -> (vector<2x2xf16>) {
    %e = arith.addf %d, %d : vector<2x2xf16>
    scf.yield %e : vector<2x2xf16>
  } else {
    scf.yield %c : vector<2x2xf16>
  }
  return %r : vector<2x2xf16>
}

// CHECK-LABEL: func.func @mma_sp_sync_not_sunk
// CHECK-NEXT: %[[D:.*]] = nvgpu.mma.sp.sync
// CHECK-NEXT: %[[R:.*]] = scf.if
func.func @mma_sp_sync_not_sunk(%cond: i1, %a: vector<4x2xf16>,
                                %b: vector<4x2xf16>, %c: vector<2x2xf16>,
                                %metadata: vector<2xi16>) -> vector<2x2xf16> {
  %d = nvgpu.mma.sp.sync (%a, %b, %c) metadata(%metadata)
      mmaShape = [16, 8, 32] :
      (vector<4x2xf16>, vector<4x2xf16>, vector<2x2xf16>) -> vector<2x2xf16>
  %r = scf.if %cond -> (vector<2x2xf16>) {
    %e = arith.addf %d, %d : vector<2x2xf16>
    scf.yield %e : vector<2x2xf16>
  } else {
    scf.yield %c : vector<2x2xf16>
  }
  return %r : vector<2x2xf16>
}
