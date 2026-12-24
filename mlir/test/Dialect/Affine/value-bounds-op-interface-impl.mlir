// RUN: mlir-opt %s -pass-pipeline='builtin.module(func.func(test-affine-reify-value-bounds))' -verify-diagnostics \
// RUN:     -split-input-file | FileCheck %s

// CHECK: #[[$map:.*]] = affine_map<()[s0, s1] -> (s0 + s1)>
// CHECK-LABEL: func @affine_apply(
//  CHECK-SAME:     %[[a:.*]]: index, %[[b:.*]]: index
//       CHECK:   %[[apply:.*]] = affine.apply #[[$map]]()[%[[a]], %[[b]]]
//       CHECK:   %[[apply:.*]] = affine.apply #[[$map]]()[%[[a]], %[[b]]]
//       CHECK:   return %[[apply]]
func.func @affine_apply(%a: index, %b: index) -> index {
  %0 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%a, %b]
  %1 = "test.reify_bound"(%0) : (index) -> (index)
  return %1 : index
}

// -----

// CHECK-LABEL: func @affine_max_lb(
//  CHECK-SAME:     %[[a:.*]]: index
//       CHECK:   %[[c2:.*]] = arith.constant 2 : index
//       CHECK:   return %[[c2]]
func.func @affine_max_lb(%a: index) -> (index) {
  // Note: There are two LBs: s0 and 2. FlatAffineValueConstraints always
  // returns the constant one at the moment.
  %1 = affine.max affine_map<()[s0] -> (s0, 2)>()[%a]
  %2 = "test.reify_bound"(%1) {type = "LB"}: (index) -> (index)
  return %2 : index
}

// -----

func.func @affine_max_ub(%a: index) -> (index) {
  %1 = affine.max affine_map<()[s0] -> (s0, 2)>()[%a]
  // expected-error @below{{could not reify bound}}
  %2 = "test.reify_bound"(%1) {type = "UB"}: (index) -> (index)
  return %2 : index
}

// -----

// CHECK-LABEL: func @affine_min_ub(
//  CHECK-SAME:     %[[a:.*]]: index
//       CHECK:   %[[c3:.*]] = arith.constant 3 : index
//       CHECK:   return %[[c3]]
func.func @affine_min_ub(%a: index) -> (index) {
  // Note: There are two UBs: s0 + 1 and 3. FlatAffineValueConstraints always
  // returns the constant one at the moment.
  %1 = affine.min affine_map<()[s0] -> (s0, 2)>()[%a]
  %2 = "test.reify_bound"(%1) {type = "UB"}: (index) -> (index)
  return %2 : index
}

// -----

func.func @affine_min_lb(%a: index) -> (index) {
  %1 = affine.min affine_map<()[s0] -> (s0, 2)>()[%a]
  // expected-error @below{{could not reify bound}}
  %2 = "test.reify_bound"(%1) {type = "LB"}: (index) -> (index)
  return %2 : index
}

// -----

// CHECK-LABEL: func @composed_affine_apply(
//       CHECK:   %[[cst:.*]] = arith.constant -8 : index
//       CHECK:   return %[[cst]]
func.func @composed_affine_apply(%i1 : index) -> (index) {
  // The ValueBoundsOpInterface implementation of affine.apply fully composes
  // the affine map (and its operands) with other affine.apply ops drawn from
  // its operands before adding it to the constraint set. This is to work
  // around a limitation in `FlatLinearConstraints`, which can currently not
  // compute a constant bound for %s. (The affine map simplification logic can
  // simplify %s to -8.)
  %i2 = affine.apply affine_map<(d0) -> ((d0 floordiv 32) * 16)>(%i1)
  %i3 = affine.apply affine_map<(d0) -> ((d0 floordiv 32) * 16 + 8)>(%i1)
  %s = affine.apply affine_map<()[s0, s1] -> (s0 - s1)>()[%i2, %i3]
  %reified = "test.reify_bound"(%s) {type = "EQ", constant} : (index) -> (index)
  return %reified : index
}


// -----

func.func @are_equal(%i1 : index) {
  %i2 = affine.apply affine_map<(d0) -> ((d0 floordiv 32) * 16)>(%i1)
  %i3 = affine.apply affine_map<(d0) -> ((d0 floordiv 32) * 16 + 8)>(%i1)
  %s = affine.apply affine_map<()[s0, s1] -> (s0 - s1)>()[%i2, %i3]
  // expected-remark @below{{false}}
   "test.compare"(%i2, %i3) : (index, index) -> ()
  return
}

// -----

// Test for affine::fullyComposeAndCheckIfEqual
func.func @composed_are_equal(%i1 : index) {
  %i2 = affine.apply affine_map<(d0) -> ((d0 floordiv 32) * 16)>(%i1)
  %i3 = affine.apply affine_map<(d0) -> ((d0 floordiv 32) * 16 + 8)>(%i1)
  %s = affine.apply affine_map<()[s0, s1] -> (s0 - s1)>()[%i2, %i3]
  // expected-remark @below{{different}}
   "test.compare"(%i2, %i3) {compose} : (index, index) -> ()
  return
}

// -----

func.func @compare_affine_max(%a: index, %b: index) {
  %0 = affine.max affine_map<()[s0, s1] -> (s0, s1)>()[%a, %b]
  // expected-remark @below{{true}}
  "test.compare"(%0, %a) {cmp = "GE"} : (index, index) -> ()
  // expected-error @below{{unknown}}
  "test.compare"(%0, %a) {cmp = "GT"} : (index, index) -> ()
  // expected-remark @below{{false}}
  "test.compare"(%0, %a) {cmp = "LT"} : (index, index) -> ()
  // expected-error @below{{unknown}}
  "test.compare"(%0, %a) {cmp = "LE"} : (index, index) -> ()
  return
}

// -----

func.func @compare_affine_min(%a: index, %b: index) {
  %0 = affine.min affine_map<()[s0, s1] -> (s0, s1)>()[%a, %b]
  // expected-error @below{{unknown}}
  "test.compare"(%0, %a) {cmp = "GE"} : (index, index) -> ()
  // expected-remark @below{{false}}
  "test.compare"(%0, %a) {cmp = "GT"} : (index, index) -> ()
  // expected-error @below{{unknown}}
  "test.compare"(%0, %a) {cmp = "LT"} : (index, index) -> ()
  // expected-remark @below{{true}}
  "test.compare"(%0, %a) {cmp = "LE"} : (index, index) -> ()
  return
}

// -----

func.func @compare_const_map() {
  %c5 = arith.constant 5 : index
  // expected-remark @below{{true}}
  "test.compare"(%c5) {cmp = "GT", rhs_map = affine_map<() -> (4)>}
      : (index) -> ()
  // expected-remark @below{{true}}
  "test.compare"(%c5) {cmp = "LT", lhs_map = affine_map<() -> (4)>}
      : (index) -> ()
  return
}

// -----

func.func @compare_maps(%a: index, %b: index) {
  // expected-remark @below{{true}}
  "test.compare"(%a, %b, %b, %a)
      {cmp = "GT", lhs_map = affine_map<(d0, d1) -> (1 + d0 + d1)>,
       rhs_map = affine_map<(d0, d1) -> (d0 + d1)>}
      : (index, index, index, index) -> ()
  return
}

// -----

// CHECK-DAG: #[[$map1:.+]] = affine_map<()[s0] -> (s0 floordiv 15)>
// CHECK-DAG: #[[$map2:.+]] = affine_map<()[s0] -> ((s0 mod 15) floordiv 5)>
// CHECK-DAG: #[[$map3:.+]] = affine_map<()[s0] -> (s0 mod 5)>
// CHECK-LABEL: func.func @delinearize_static
// CHECK-SAME: (%[[arg0:.+]]: index)
// CHECK-DAG: %[[v1:.+]] = affine.apply #[[$map1]]()[%[[arg0]]]
// CHECK-DAG: %[[v2:.+]] = affine.apply #[[$map2]]()[%[[arg0]]]
// CHECK-DAG: %[[v3:.+]] = affine.apply #[[$map3]]()[%[[arg0]]]
// CHECK: return %[[v1]], %[[v2]], %[[v3]]
func.func @delinearize_static(%arg0: index) -> (index, index, index) {
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %0:3 = affine.delinearize_index %arg0 into (2, 3, 5) : index, index, index
  %1 = "test.reify_bound"(%0#0) {type = "EQ"} : (index) -> (index)
  %2 = "test.reify_bound"(%0#1) {type = "EQ"} : (index) -> (index)
  %3 = "test.reify_bound"(%0#2) {type = "EQ"} : (index) -> (index)
  // expected-remark @below{{true}}
  "test.compare"(%0#0, %c2) {cmp = "LT"} : (index, index) -> ()
  // expected-remark @below{{true}}
  "test.compare"(%0#1, %c3) {cmp = "LT"} : (index, index) -> ()
  return %1, %2, %3 : index, index, index
}

// -----

// CHECK-DAG: #[[$map1:.+]] = affine_map<()[s0] -> (s0 floordiv 15)>
// CHECK-DAG: #[[$map2:.+]] = affine_map<()[s0] -> ((s0 mod 15) floordiv 5)>
// CHECK-DAG: #[[$map3:.+]] = affine_map<()[s0] -> (s0 mod 5)>
// CHECK-LABEL: func.func @delinearize_static_no_outer_bound
// CHECK-SAME: (%[[arg0:.+]]: index)
// CHECK-DAG: %[[v1:.+]] = affine.apply #[[$map1]]()[%[[arg0]]]
// CHECK-DAG: %[[v2:.+]] = affine.apply #[[$map2]]()[%[[arg0]]]
// CHECK-DAG: %[[v3:.+]] = affine.apply #[[$map3]]()[%[[arg0]]]
// CHECK: return %[[v1]], %[[v2]], %[[v3]]
func.func @delinearize_static_no_outer_bound(%arg0: index) -> (index, index, index) {
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %0:3 = affine.delinearize_index %arg0 into (3, 5) : index, index, index
  %1 = "test.reify_bound"(%0#0) {type = "EQ"} : (index) -> (index)
  %2 = "test.reify_bound"(%0#1) {type = "EQ"} : (index) -> (index)
  %3 = "test.reify_bound"(%0#2) {type = "EQ"} : (index) -> (index)
  "test.compaare"(%0#0, %c2) {cmp = "LT"} : (index, index) -> ()
  // expected-remark @below{{true}}
  "test.compare"(%0#1, %c3) {cmp = "LT"} : (index, index) -> ()
  return %1, %2, %3 : index, index, index
}

// -----

// CHECK: #[[$map:.+]] = affine_map<()[s0, s1] -> (s0 + s1 * 3)>
// CHECK-LABEL: func.func @linearize_static
// CHECK-SAME: (%[[arg0:.+]]: index, %[[arg1:.+]]: index)
// CHECK: %[[v1:.+]] = affine.apply #[[$map]]()[%[[arg1]], %[[arg0]]]
// CHECK: return %[[v1]]
func.func @linearize_static(%arg0: index, %arg1: index)  -> index {
  %c6 = arith.constant 6 : index
  %0 = affine.linearize_index disjoint [%arg0, %arg1] by (2, 3) : index
  %1 = "test.reify_bound"(%0) {type = "EQ"} : (index) -> (index)
  // expected-remark @below{{true}}
  "test.compare"(%0, %c6) {cmp = "LT"} : (index, index) -> ()
  return %1 : index
}

// -----

// CHECK: #[[$map:.+]] = affine_map<()[s0, s1] -> (s0 + s1 * 3)>
// CHECK-LABEL: func.func @linearize_static_no_outer_bound
// CHECK-SAME: (%[[arg0:.+]]: index, %[[arg1:.+]]: index)
// CHECK: %[[v1:.+]] = affine.apply #[[$map]]()[%[[arg1]], %[[arg0]]]
// CHECK: return %[[v1]]
func.func @linearize_static_no_outer_bound(%arg0: index, %arg1: index)  -> index {
  %c6 = arith.constant 6 : index
  %0 = affine.linearize_index disjoint [%arg0, %arg1] by (3) : index
  %1 = "test.reify_bound"(%0) {type = "EQ"} : (index) -> (index)
  // expected-error @below{{unknown}}
  "test.compare"(%0, %c6) {cmp = "LT"} : (index, index) -> ()
  return %1 : index
}

// -----

// The induction variable of an affine.for with constant bounds is bounded below
// by the lower bound and above by `lb + (tripCount - 1) * step`.

func.func @affine_for_iv_constant_bounds() {
  %c0 = arith.constant 0 : index
  %c384 = arith.constant 384 : index
  %c385 = arith.constant 385 : index
  affine.for %i = 0 to 385 step 128 {
    // expected-remark @below{{true}}
    "test.compare"(%i, %c0) {cmp = "GE"} : (index, index) -> ()
    // expected-remark @below{{true}}
    "test.compare"(%i, %c384) {cmp = "LE"} : (index, index) -> ()
    // expected-remark @below{{true}}
    "test.compare"(%i, %c385) {cmp = "LT"} : (index, index) -> ()
  }
  return
}

// -----

// Step alignment: `0 to 300 step 128` yields only {0, 128, 256}, so the
// induction variable never exceeds 256 even though the upper bound is 300.

func.func @affine_for_iv_step_alignment() {
  %c256 = arith.constant 256 : index
  affine.for %i = 0 to 300 step 128 {
    // expected-remark @below{{true}}
    "test.compare"(%i, %c256) {cmp = "LE"} : (index, index) -> ()
  }
  return
}

// -----

// Non-zero lower bound: `5 to 300 step 128` yields {5, 133, 261}.

func.func @affine_for_iv_nonzero_lb() {
  %c5 = arith.constant 5 : index
  %c261 = arith.constant 261 : index
  affine.for %i = 5 to 300 step 128 {
    // expected-remark @below{{true}}
    "test.compare"(%i, %c5) {cmp = "GE"} : (index, index) -> ()
    // expected-remark @below{{true}}
    "test.compare"(%i, %c261) {cmp = "LE"} : (index, index) -> ()
  }
  return
}

// -----

// Bounds given as affine maps over loop-invariant values are handled as well,
// including the step-aligned upper bound: `%n to %n + 300 step 128` yields
// {%n, %n + 128, %n + 256}.

func.func @affine_for_iv_symbolic_bounds(%n: index) {
  %ub = affine.apply affine_map<()[s0] -> (s0 + 256)>()[%n]
  affine.for %i = affine_map<()[s0] -> (s0)>()[%n]
            to affine_map<()[s0] -> (s0 + 300)>()[%n] step 128 {
    // expected-remark @below{{true}}
    "test.compare"(%i, %n) {cmp = "GE"} : (index, index) -> ()
    // expected-remark @below{{true}}
    "test.compare"(%i, %ub) {cmp = "LE"} : (index, index) -> ()
  }
  return
}

// -----

// A `max`/`min` bound constrains the induction variable by every result of the
// map. The step is not taken into account for such loops, so the tighter bound
// `%i <= 256` implied by `step 128` cannot be proven here.

func.func @affine_for_iv_multi_result_bounds(%n: index) {
  %c0 = arith.constant 0 : index
  %c256 = arith.constant 256 : index
  %c300 = arith.constant 300 : index
  affine.for %i = max affine_map<()[s0] -> (0, s0)>()[%n] to 300 step 128 {
    // expected-remark @below{{true}}
    "test.compare"(%i, %c0) {cmp = "GE"} : (index, index) -> ()
    // expected-remark @below{{true}}
    "test.compare"(%i, %n) {cmp = "GE"} : (index, index) -> ()
    // expected-remark @below{{true}}
    "test.compare"(%i, %c300) {cmp = "LT"} : (index, index) -> ()
    // expected-error @below{{unknown}}
    "test.compare"(%i, %c256) {cmp = "LE"} : (index, index) -> ()
  }
  return
}

// -----

// Proving %x < %y requires the bounds of both IVs.
func.func @affine_parallel_multiple_ivs() {
  affine.parallel (%x, %y) = (0, 4) to (4, 8) {
    // expected-remark @below{{true}}
    "test.compare"(%x, %y) {cmp = "LT"} : (index, index) -> ()
  }
  return
}

// -----

// The parallel loop bounds imply 0 <= w - q <= 3, but not w == q.
func.func @parallel_wave() {
  %c0 = arith.constant 0 : index
  %c3 = arith.constant 3 : index
  affine.for %w = 0 to 6 {
    affine.parallel (%q) = (max(%w - 3, 0)) to (min(%w + 1, 3)) {
      %diff = affine.apply affine_map<(d0, d1) -> (d0 - d1)>(%w, %q)
      // expected-remark @below{{true}}
      "test.compare"(%diff, %c0) {cmp = "GE"} : (index, index) -> ()
      // expected-remark @below{{true}}
      "test.compare"(%diff, %c3) {cmp = "LE"} : (index, index) -> ()
      // expected-error @below{{unknown}}
      "test.compare"(%w, %q) {cmp = "EQ"} : (index, index) -> ()
    }
  }
  return
}

// -----

// Tiled `scf.for` + `affine.min` remainder. `%tile = minui(1, %n)` so
// `%tile <= 1`, hence `%bytes = affine.min * 64` is `<= 64`. `{constant}`
// reifies an exclusive UB, so the bound is 65.
//
// `affine.min` inserts `%iv`, `%ub`, and `%tile` as symbols. Processing
// `%ub = arith.minui` calls `isProvablyNonNegative`, which inserts a new
// SetDim and shifts every symbol column. The worklist must still visit
// `%tile`; otherwise the bound is the remainder `16384 * 64` (exclusive
// 1048577) and `tile <= 1` is never added.
// CHECK-LABEL: func @affine_min_scf_for_stale_worklist_minui_tile
//       CHECK:   %[[c65:.*]] = arith.constant 65 : index
//       CHECK:   scf.yield %[[c65]]
func.func @affine_min_scf_for_stale_worklist_minui_tile(%n: index) -> index {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c64 = arith.constant 64 : index
  %c16384 = arith.constant 16384 : index
  %ub = arith.minui %n, %c16384 : index
  %tile = arith.minui %c1, %n : index
  %ret = scf.for %iv = %c0 to %ub step %tile iter_args(%acc = %c0) -> index {
    %min = affine.min affine_map<(d0)[s0, s1] -> (-d0 + s0, s1)>(%iv)[%ub, %tile]
    %bytes = arith.muli %min, %c64 : index
    %bound = "test.reify_bound"(%bytes) {type = "UB", constant} : (index) -> (index)
    scf.yield %bound : index
  }
  return %ret : index
}

// -----

// Same min, but the remainder is `arith.subi` + `arith.minui`. Tile is
// processed, so the exclusive UB is 65 even before the worklist identity
// fix.
// CHECK-LABEL: func @affine_min_scf_for_minui_remainder
//       CHECK:   %[[c65:.*]] = arith.constant 65 : index
//       CHECK:   scf.yield %[[c65]]
func.func @affine_min_scf_for_minui_remainder(%n: index) -> index {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c64 = arith.constant 64 : index
  %c16384 = arith.constant 16384 : index
  %ub = arith.minui %n, %c16384 : index
  %tile = arith.minui %c1, %n : index
  %ret = scf.for %iv = %c0 to %ub step %tile iter_args(%acc = %c0) -> index {
    %rem = arith.subi %ub, %iv : index
    %min = arith.minui %rem, %tile : index
    %bytes = arith.muli %min, %c64 : index
    %bound = "test.reify_bound"(%bytes) {type = "UB", constant} : (index) -> (index)
    scf.yield %bound : index
  }
  return %ret : index
}

// -----

// CHECK-LABEL: func @affine_for_mixed_iter_args(
//  CHECK-SAME:     %[[t:.*]]: tensor<?xf32>
//       CHECK:   %[[dim:.*]] = tensor.dim %[[t]]
//       CHECK:   "test.some_use"(%[[dim]])
//       CHECK:   %[[dim:.*]] = tensor.dim %[[t]]
//       CHECK:   "test.some_use"(%[[dim]])
func.func @affine_for_mixed_iter_args(%t: tensor<?xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %0:2 = affine.for %i = 0 to 4 iter_args(%n = %c0, %arg = %t) -> (index, tensor<?xf32>) {
    %1 = "test.reify_bound"(%arg) {type = "EQ", dim = 0} : (tensor<?xf32>) -> (index)
    "test.some_use"(%1) : (index) -> ()
    %n2 = arith.addi %n, %c1 : index
    affine.yield %n2, %arg : index, tensor<?xf32>
  }
  %2 = "test.reify_bound"(%0#1) {type = "EQ", dim = 0} : (tensor<?xf32>) -> (index)
  "test.some_use"(%2) : (index) -> ()
  return
}

// -----

func.func @affine_for_swapping_yield(%t1: tensor<?xf32>, %t2: tensor<?xf32>) {
  %r1, %r2 = affine.for %i = 0 to 4 iter_args(%a = %t1, %b = %t2) -> (tensor<?xf32>, tensor<?xf32>) {
    affine.yield %b, %a : tensor<?xf32>, tensor<?xf32>
  }
  // expected-error @below{{could not reify bound}}
  %0 = "test.reify_bound"(%r1) {type = "EQ", dim = 0} : (tensor<?xf32>) -> (index)
  "test.some_use"(%0) : (index) -> ()
  return
}

// -----

// CHECK-LABEL: func @affine_for_memref(
//  CHECK-SAME:     %[[m:.*]]: memref<?xf32>
//       CHECK:   %[[dim:.*]] = memref.dim %[[m]]
//       CHECK:   "test.some_use"(%[[dim]])
func.func @affine_for_memref(%m: memref<?xf32>) {
  %0 = affine.for %i = 0 to 4 iter_args(%arg = %m) -> memref<?xf32> {
    affine.yield %arg : memref<?xf32>
  }
  %1 = "test.reify_bound"(%0) {type = "EQ", dim = 0} : (memref<?xf32>) -> (index)
  "test.some_use"(%1) : (index) -> ()
  return
}
