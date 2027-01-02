// RUN: fir-opt --loop-versioning %s | FileCheck %s
// RUN: fir-opt --loop-versioning --canonicalize --cfg-conversion --cg-rewrite \
// RUN:   --fir-to-llvm-ir="target=x86_64-unknown-linux-gnu" \
// RUN:   --reconcile-unrealized-casts %s | FileCheck %s --check-prefix=LLVM

// Loop invariant lower bounds are folded into the base address before the
// loop. The biased address may lie outside the array, so its GEP must not
// have inbounds, nusw or nuw.

module attributes {dlti.dl_spec = #dlti.dl_spec<>} {
  // CHECK-LABEL: func.func @invariant_lower_bounds(
  // CHECK-SAME: %[[A:[^:]+]]: !fir.box<!fir.array<?x?xf64>>, %[[L0:[^:]+]]: index, %[[L1:[^:]+]]: index,
  // CHECK: %[[ZERO:[^ ]+]] = arith.constant 0 : index
  // CHECK: %[[ONE:[^ ]+]] = arith.constant 1 : index
  // CHECK: %[[D:[^:]+]]:3 = fir.box_dims %[[A]], %[[ONE]] :
  // CHECK: fir.if
  // CHECK: %[[ADDR:[^ ]+]] = fir.box_addr
  // CHECK: %[[THREE:[^ ]+]] = arith.constant 3 : index
  // CHECK: %[[S:[^ ]+]] = arith.shrsi %[[D]]#2, %[[THREE]] exact : index
  // CHECK: %[[T:[^ ]+]] = arith.muli %[[S]], %[[L1]] : index
  // CHECK: %[[O:[^ ]+]] = arith.addi %[[L0]], %[[T]] : index
  // CHECK: %[[Z:[^ ]+]] = arith.constant 0 : index
  // CHECK: %[[N:[^ ]+]] = arith.subi %[[Z]], %[[O]] : index
  // CHECK: %[[B:[^ ]+]] = fir.coordinate_of %[[ADDR]], %[[N]] :
  // CHECK: %[[C:[^ ]+]] = fir.convert %[[B]] :
  // CHECK: fir.do_loop %[[I:[^ ]+]] =
  // CHECK: %[[M:[^ ]+]] = arith.muli %[[S]], %[[I]] : index
  // CHECK: %[[FLAT:[^ ]+]] = arith.addi %[[M]], %[[I]] : index
  // CHECK: fir.coordinate_of %[[C]], %[[FLAT]] :

  // LLVM-LABEL: llvm.func @invariant_lower_bounds(
  // LLVM: %[[B:[^ ]+]] = llvm.getelementptr %{{[^[]+}}[%{{[^]]+}}] : (!llvm.ptr, i64) -> !llvm.ptr, f64
  // LLVM: llvm.getelementptr {{(nusw[|]nuw |nusw |nuw )?}}%[[B]][%{{[^]]+}}] : (!llvm.ptr, i64) -> !llvm.ptr, f64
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
  // LLVM-LABEL: llvm.func @loop_lower_bound(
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
