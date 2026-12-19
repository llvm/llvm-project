// RUN: fir-opt --loop-versioning %s | FileCheck %s
// RUN: fir-opt --loop-versioning --canonicalize --cfg-conversion --cg-rewrite \
// RUN:   --fir-to-llvm-ir="target=x86_64-unknown-linux-gnu" \
// RUN:   --reconcile-unrealized-casts %s | FileCheck %s --check-prefix=LLVM

// Loop invariant lower bounds are folded into the base address before the
// loop. The biased address may lie outside the array, so it must not be
// formed with an inbounds GEP.

module attributes {dlti.dl_spec = #dlti.dl_spec<>} {
  // CHECK-LABEL: func.func @invariant_lower_bounds(
  // CHECK: fir.if
  // CHECK: %[[BIASED:.*]] = fir.coordinate_of %{{.*}}, %{{.*}} : (!fir.ref<!fir.array<?xf64>>, index) -> !fir.ref<f64>
  // CHECK: %[[BASE:.*]] = fir.convert %[[BIASED]] : (!fir.ref<f64>) -> !fir.ref<!fir.array<?xf64>>
  // CHECK: fir.do_loop
  // CHECK-NOT: arith.subi
  // CHECK: fir.coordinate_of %[[BASE]], %{{.*}}
  // LLVM-LABEL: llvm.func @invariant_lower_bounds(
  // LLVM-NOT: inbounds
  func.func @invariant_lower_bounds(%a: !fir.box<!fir.array<?x?xf64>>, %lb0: index, %lb1: index, %n: index) -> f64 {
    %c1 = arith.constant 1 : index
    %cst = arith.constant 0.0 : f64
    %shift = fir.shift %lb0, %lb1 : (index, index) -> !fir.shift<2>
    %sum = fir.do_loop %i = %c1 to %n step %c1 iter_args(%acc = %cst) -> (f64) {
      %p = fir.array_coor %a(%shift) %i, %i : (!fir.box<!fir.array<?x?xf64>>, !fir.shift<2>, index, index) -> !fir.ref<f64>
      %v = fir.load %p : !fir.ref<f64>
      %s = arith.addf %acc, %v : f64
      fir.result %s : f64
    }
    return %sum : f64
  }

  // A lower bound computed inside the loop cannot be folded into the base.
  // CHECK-LABEL: func.func @loop_lower_bound(
  // CHECK: fir.if
  // CHECK-NOT: fir.coordinate_of
  // CHECK: fir.do_loop
  // CHECK: arith.subi
  // CHECK: fir.coordinate_of
  func.func @loop_lower_bound(%a: !fir.box<!fir.array<?x?xf64>>, %lb: index, %n: index) -> f64 {
    %c1 = arith.constant 1 : index
    %cst = arith.constant 0.0 : f64
    %sum = fir.do_loop %i = %c1 to %n step %c1 iter_args(%acc = %cst) -> (f64) {
      %l = arith.addi %lb, %i : index
      %shift = fir.shift %l, %l : (index, index) -> !fir.shift<2>
      %p = fir.array_coor %a(%shift) %i, %i : (!fir.box<!fir.array<?x?xf64>>, !fir.shift<2>, index, index) -> !fir.ref<f64>
      %v = fir.load %p : !fir.ref<f64>
      %s = arith.addf %acc, %v : f64
      fir.result %s : f64
    }
    return %sum : f64
  }
}
