// RUN: mlir-opt -split-input-file \
// RUN:   -test-xegpu-coalesce-gather-scatter="analyze-only=true" %s | FileCheck %s

// Contiguity analysis: stamps the `contiguity` attribute on gather/scatter ops
// whose offsets are contiguous (runs of >= 2) along the innermost dimension.
// The stamped value is the inner-dim contiguity, rounded down to a divisor of
// the inner extent. The analysis is target-independent and mask-independent;
// the lane_data split and any access-pattern gating live in the consumer.

// -----
// 1-D vector.step -> stride-1, fully contiguous over the 32-element inner dim.
// CHECK-LABEL: func.func @load_step_offsets(
// CHECK: xegpu.load
// CHECK-SAME: <{contiguity = 32 : i64}>
// CHECK-SAME: : i64, vector<32xindex>, vector<32xi1> -> vector<32xf32>
func.func @load_step_offsets(%ptr: i64) -> vector<32xf32> {
  %offsets = vector.step : vector<32xindex>
  %mask = arith.constant dense<true> : vector<32xi1>
  %v = xegpu.load %ptr[%offsets], %mask
      : i64, vector<32xindex>, vector<32xi1> -> vector<32xf32>
  return %v : vector<32xf32>
}

// -----
// Dense stride-1 constant offsets -> contiguity 32.
// CHECK-LABEL: func.func @load_dense_ap_offsets(
// CHECK: xegpu.load
// CHECK-SAME: <{contiguity = 32 : i64}>
func.func @load_dense_ap_offsets(%ptr: i64) -> vector<32xi32> {
  %offsets = arith.constant dense<[
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
  ]> : vector<32xindex>
  %mask = arith.constant dense<true> : vector<32xi1>
  %v = xegpu.load %ptr[%offsets], %mask
      : i64, vector<32xindex>, vector<32xi1> -> vector<32xi32>
  return %v : vector<32xi32>
}

// -----
// Stride-4 offsets: not contiguous, no attribute stamped.
// CHECK-LABEL: func.func @load_stride4_no_attr(
// CHECK: xegpu.load
// CHECK-NOT: contiguity
// CHECK-SAME: : i64, vector<32xindex>, vector<32xi1> -> vector<32xf32>
func.func @load_stride4_no_attr(%ptr: i64) -> vector<32xf32> {
  %c4 = arith.constant 4 : index
  %step = vector.step : vector<32xindex>
  %splat = vector.broadcast %c4 : index to vector<32xindex>
  %offsets = arith.muli %step, %splat : vector<32xindex>
  %mask = arith.constant dense<true> : vector<32xi1>
  %v = xegpu.load %ptr[%offsets], %mask
      : i64, vector<32xindex>, vector<32xi1> -> vector<32xf32>
  return %v : vector<32xf32>
}

// -----
// All-equal offsets: inner dim is constant, not contiguous -> no attribute.
// CHECK-LABEL: func.func @load_broadcast_offsets_no_attr(
// CHECK: xegpu.load
// CHECK-NOT: contiguity
func.func @load_broadcast_offsets_no_attr(%ptr: i64) -> vector<32xf32> {
  %offsets = arith.constant dense<0> : vector<32xindex>
  %mask = arith.constant dense<true> : vector<32xi1>
  %v = xegpu.load %ptr[%offsets], %mask
      : i64, vector<32xindex>, vector<32xi1> -> vector<32xf32>
  return %v : vector<32xf32>
}

// -----
// The analysis is mask-independent: a partial mask still gets the attribute
// (the mask check is a consumer concern).
// CHECK-LABEL: func.func @load_partial_mask(
// CHECK: xegpu.load
// CHECK-SAME: <{contiguity = 32 : i64}>
func.func @load_partial_mask(%ptr: i64, %mask: vector<32xi1>) -> vector<32xf32> {
  %offsets = vector.step : vector<32xindex>
  %v = xegpu.load %ptr[%offsets], %mask
      : i64, vector<32xindex>, vector<32xi1> -> vector<32xf32>
  return %v : vector<32xf32>
}

// -----
// Store with vector.step offsets -> contiguity 32 on the store.
// CHECK-LABEL: func.func @store_step_offsets(
// CHECK: xegpu.store
// CHECK-SAME: <{contiguity = 32 : i64}>
func.func @store_step_offsets(%ptr: i64, %v: vector<32xf32>) {
  %offsets = vector.step : vector<32xindex>
  %mask = arith.constant dense<true> : vector<32xi1>
  xegpu.store %v, %ptr[%offsets], %mask
      : vector<32xf32>, i64, vector<32xindex>, vector<32xi1>
  return
}

// -----
// 2-D leading-unit dim: contiguity measured on the inner dim -> 32.
// CHECK-LABEL: func.func @load_2d_leading_unit(
// CHECK: xegpu.load
// CHECK-SAME: <{contiguity = 32 : i64}>
func.func @load_2d_leading_unit(%ptr: i64) -> vector<1x32xf32> {
  %step = vector.step : vector<32xindex>
  %offsets = vector.shape_cast %step : vector<32xindex> to vector<1x32xindex>
  %mask = arith.constant dense<true> : vector<1x32xi1>
  %v = xegpu.load %ptr[%offsets], %mask
      : i64, vector<1x32xindex>, vector<1x32xi1> -> vector<1x32xf32>
  return %v : vector<1x32xf32>
}

// -----
// True 2-D dense AP: each row stride-1 over 16 -> contiguity 16.
// CHECK-LABEL: func.func @load_2d_dense_ap(
// CHECK: xegpu.load
// CHECK-SAME: <{contiguity = 16 : i64}>
func.func @load_2d_dense_ap(%ptr: i64) -> vector<2x16xf32> {
  %offsets = arith.constant dense<[
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]
  ]> : vector<2x16xindex>
  %mask = arith.constant dense<true> : vector<2x16xi1>
  %v = xegpu.load %ptr[%offsets], %mask
      : i64, vector<2x16xindex>, vector<2x16xi1> -> vector<2x16xf32>
  return %v : vector<2x16xf32>
}

// -----
// 2-D dense values whose inner row is not a stride-1 AP: no attribute.
// CHECK-LABEL: func.func @load_2d_non_ap(
// CHECK: xegpu.load
// CHECK-NOT: contiguity
func.func @load_2d_non_ap(%ptr: i64) -> vector<2x16xf32> {
  %offsets = arith.constant dense<[
    [0, 1, 2, 3, 4, 5, 6, 7, 100, 9, 10, 11, 12, 13, 14, 15],
    [16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]
  ]> : vector<2x16xindex>
  %mask = arith.constant dense<true> : vector<2x16xi1>
  %v = xegpu.load %ptr[%offsets], %mask
      : i64, vector<2x16xindex>, vector<2x16xi1> -> vector<2x16xf32>
  return %v : vector<2x16xf32>
}

// -----
// `divui` by a constant equal to the inner stride recovers stride-1
// contiguity: (step * 2) / 2 = [0,1,..,31] -> contiguity 32. The dividend is
// derived from vector.step (not a constant) so the divui is genuinely
// exercised even if the solver later folds all-constant arith ops.
// CHECK-LABEL: func.func @load_divui_recovers(
// CHECK: xegpu.load
// CHECK-SAME: <{contiguity = 32 : i64}>
func.func @load_divui_recovers(%ptr: i64) -> vector<32xf32> {
  %step = vector.step : vector<32xindex>
  %c2 = arith.constant dense<2> : vector<32xindex>
  %even = arith.muli %step, %c2 : vector<32xindex>
  %offsets = arith.divui %even, %c2 : vector<32xindex>
  %mask = arith.constant dense<true> : vector<32xi1>
  %v = xegpu.load %ptr[%offsets], %mask
      : i64, vector<32xindex>, vector<32xi1> -> vector<32xf32>
  return %v : vector<32xf32>
}

// -----
// `divui` by a constant that does not divide the inner stride: not recovered.
// CHECK-LABEL: func.func @load_divui_non_divisor(
// CHECK: xegpu.load
// CHECK-NOT: contiguity
func.func @load_divui_non_divisor(%ptr: i64) -> vector<16xf32> {
  %step = vector.step : vector<16xindex>
  %c2 = arith.constant dense<2> : vector<16xindex>
  %even = arith.muli %step, %c2 : vector<16xindex>
  %c3 = arith.constant dense<3> : vector<16xindex>
  %offsets = arith.divui %even, %c3 : vector<16xindex>
  %mask = arith.constant dense<true> : vector<16xi1>
  %v = xegpu.load %ptr[%offsets], %mask
      : i64, vector<16xindex>, vector<16xi1> -> vector<16xf32>
  return %v : vector<16xf32>
}

// -----
// `remui` collapsing each element to a constant residue: inner dim is uniform,
// not contiguous -> no attribute.
// CHECK-LABEL: func.func @load_remui_inner_uniform(
// CHECK: xegpu.load
// CHECK-NOT: contiguity
func.func @load_remui_inner_uniform(%ptr: i64) -> vector<16xf32> {
  %step = vector.step : vector<16xindex>
  %c2 = arith.constant dense<2> : vector<16xindex>
  %even = arith.muli %step, %c2 : vector<16xindex>
  %offsets = arith.remui %even, %c2 : vector<16xindex>
  %mask = arith.constant dense<true> : vector<16xi1>
  %v = xegpu.load %ptr[%offsets], %mask
      : i64, vector<16xindex>, vector<16xi1> -> vector<16xf32>
  return %v : vector<16xf32>
}

// -----
// `shli` then `shrui` cancel: (step << 1) >> 1 -> stride 1 -> contiguity 32.
// CHECK-LABEL: func.func @load_shli_then_shrui(
// CHECK: xegpu.load
// CHECK-SAME: <{contiguity = 32 : i64}>
func.func @load_shli_then_shrui(%ptr: i64) -> vector<32xf32> {
  %step = vector.step : vector<32xindex>
  %k = arith.constant dense<1> : vector<32xindex>
  %doubled = arith.shli %step, %k : vector<32xindex>
  %offsets = arith.shrui %doubled, %k : vector<32xindex>
  %mask = arith.constant dense<true> : vector<32xi1>
  %v = xegpu.load %ptr[%offsets], %mask
      : i64, vector<32xindex>, vector<32xi1> -> vector<32xf32>
  return %v : vector<32xf32>
}

// -----
// `shli` alone scales the stride to 2: not contiguous -> no attribute.
// CHECK-LABEL: func.func @load_shli_unchanged(
// CHECK: xegpu.load
// CHECK-NOT: contiguity
func.func @load_shli_unchanged(%ptr: i64) -> vector<32xf32> {
  %step = vector.step : vector<32xindex>
  %k = arith.constant dense<1> : vector<32xindex>
  %offsets = arith.shli %step, %k : vector<32xindex>
  %mask = arith.constant dense<true> : vector<32xi1>
  %v = xegpu.load %ptr[%offsets], %mask
      : i64, vector<32xindex>, vector<32xi1> -> vector<32xf32>
  return %v : vector<32xf32>
}

// -----
// `select` between two AP arms with matching inner-dim properties preserves
// contiguity 32.
// CHECK-LABEL: func.func @load_select_two_aps(
// CHECK: xegpu.load
// CHECK-SAME: <{contiguity = 32 : i64}>
func.func @load_select_two_aps(%ptr: i64, %cond: i1) -> vector<32xf32> {
  %step = vector.step : vector<32xindex>
  %a = arith.constant dense<0>  : vector<32xindex>
  %b = arith.constant dense<64> : vector<32xindex>
  %baseA = arith.addi %step, %a : vector<32xindex>
  %baseB = arith.addi %step, %b : vector<32xindex>
  %offsets = arith.select %cond, %baseA, %baseB : vector<32xindex>
  %mask = arith.constant dense<true> : vector<32xi1>
  %v = xegpu.load %ptr[%offsets], %mask
      : i64, vector<32xindex>, vector<32xi1> -> vector<32xf32>
  return %v : vector<32xf32>
}

// -----
// The pattern `(254 + [0, 2, 4, 6]) / 2` in i8 wraps: 254 + 2 is 0. The
// offsets are [127, 0, 1, 2], so they are not one run. The analysis does not
// track integers narrower than 32 bits, so no attribute is set.
// CHECK-LABEL: func.func @load_div_wrapped_i8(
// CHECK: xegpu.load
// CHECK-NOT: contiguity
// CHECK-SAME: -> vector<4xf32>
func.func @load_div_wrapped_i8(%ptr: i64) -> vector<4xf32> {
  %bbase = arith.constant dense<254> : vector<4xi8>
  %step2 = arith.constant dense<[0, 2, 4, 6]> : vector<4xi8>
  %two = arith.constant dense<2> : vector<4xi8>
  %sum = arith.addi %bbase, %step2 : vector<4xi8>
  %quotient = arith.divui %sum, %two : vector<4xi8>
  %offsets = arith.index_cast %quotient : vector<4xi8> to vector<4xindex>
  %mask = arith.constant dense<true> : vector<4xi1>
  %v = xegpu.load %ptr[%offsets], %mask
      : i64, vector<4xindex>, vector<4xi1> -> vector<4xf32>
  return %v : vector<4xf32>
}

// -----
// A cast from index to i32 can truncate. With %base = 2^31 - 2, the i32
// values are [2^31 - 2, 2^31 - 1, -2^31, ...], which is not one run. So the
// cast drops the contiguity, and no attribute is set.
// CHECK-LABEL: func.func @load_truncating_index_cast(
// CHECK: xegpu.load
// CHECK-NOT: contiguity
// CHECK-SAME: -> vector<16xf32>
func.func @load_truncating_index_cast(%ptr: i64, %base: index) -> vector<16xf32> {
  %bbase = vector.broadcast %base : index to vector<16xindex>
  %step = vector.step : vector<16xindex>
  %wide = arith.addi %bbase, %step : vector<16xindex>
  %narrow = arith.index_cast %wide : vector<16xindex> to vector<16xi32>
  %offsets = arith.index_cast %narrow : vector<16xi32> to vector<16xindex>
  %mask = arith.constant dense<true> : vector<16xi1>
  %v = xegpu.load %ptr[%offsets], %mask
      : i64, vector<16xindex>, vector<16xi1> -> vector<16xf32>
  return %v : vector<16xf32>
}

// -----
// `index_castui` zero-extends. With a 64-bit index, [-2, -1, 0, 1] becomes
// [2^32 - 2, 2^32 - 1, 0, 1], which is not one run. No attribute is set.
// CHECK-LABEL: func.func @load_unsigned_index_cast(
// CHECK: xegpu.load
// CHECK-NOT: contiguity
// CHECK-SAME: -> vector<4xf32>
func.func @load_unsigned_index_cast(%ptr: i64) -> vector<4xf32> {
  %narrow = arith.constant dense<[-2, -1, 0, 1]> : vector<4xi32>
  %offsets = arith.index_castui %narrow : vector<4xi32> to vector<4xindex>
  %mask = arith.constant dense<true> : vector<4xi1>
  %v = xegpu.load %ptr[%offsets], %mask
      : i64, vector<4xindex>, vector<4xi1> -> vector<4xf32>
  return %v : vector<4xf32>
}

// -----
// The add has no signed wrap (`nsw`). A cast from i32 to index sign-extends
// and cannot truncate, so it keeps every fact: the offsets stay one run of 16.
// CHECK-LABEL: func.func @load_sign_extending_index_cast(
// CHECK: xegpu.load
// CHECK-SAME: <{contiguity = 16 : i64}>
func.func @load_sign_extending_index_cast(%ptr: i64, %base: i32) -> vector<16xf32> {
  %bbase = vector.broadcast %base : i32 to vector<16xi32>
  %step = arith.constant dense<[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]> : vector<16xi32>
  %narrow = arith.addi %bbase, %step overflow<nsw> : vector<16xi32>
  %offsets = arith.index_cast %narrow : vector<16xi32> to vector<16xindex>
  %mask = arith.constant dense<true> : vector<16xi1>
  %v = xegpu.load %ptr[%offsets], %mask
      : i64, vector<16xindex>, vector<16xi1> -> vector<16xf32>
  return %v : vector<16xf32>
}

// -----
// 2^32 + 1 cast to i32 is 1, and cast back to index it stays 1. So the
// offsets are `step * 1`, one run of 16.
// CHECK-LABEL: func.func @load_index_cast_folds_constant(
// CHECK: xegpu.load
// CHECK-SAME: <{contiguity = 16 : i64}>
func.func @load_index_cast_folds_constant(%ptr: i64) -> vector<16xf32> {
  %cbig = arith.constant dense<4294967297> : vector<16xindex>
  %narrow = arith.index_cast %cbig : vector<16xindex> to vector<16xi32>
  %one = arith.index_cast %narrow : vector<16xi32> to vector<16xindex>
  %step = vector.step : vector<16xindex>
  %offsets = arith.muli %step, %one : vector<16xindex>
  %mask = arith.constant dense<true> : vector<16xi1>
  %v = xegpu.load %ptr[%offsets], %mask
      : i64, vector<16xindex>, vector<16xi1> -> vector<16xf32>
  return %v : vector<16xf32>
}

// -----
// The difference between these two constants does not fit in int64_t. They
// are not a run, so no attribute is set.
// CHECK-LABEL: func.func @load_constant_difference_overflow(
// CHECK: xegpu.load
// CHECK-NOT: contiguity
// CHECK-SAME: -> vector<2xf32>
func.func @load_constant_difference_overflow(%ptr: i64) -> vector<2xf32> {
  %offsets = arith.constant
      dense<[9223372036854775807, -9223372036854775808]> : vector<2xindex>
  %mask = arith.constant dense<true> : vector<2xi1>
  %v = xegpu.load %ptr[%offsets], %mask
      : i64, vector<2xindex>, vector<2xi1> -> vector<2xf32>
  return %v : vector<2xf32>
}

// -----
// For a 64-bit index, `divui` reads -2 as 2^64 - 2. The offsets are
// [2^63 - 1, 0, 1, 2], so they are not one run. No attribute is set.
// CHECK-LABEL: func.func @load_divui_negative(
// CHECK: xegpu.load
// CHECK-NOT: contiguity
// CHECK-SAME: -> vector<4xf32>
func.func @load_divui_negative(%ptr: i64) -> vector<4xf32> {
  %even = arith.constant dense<[-2, 0, 2, 4]> : vector<4xindex>
  %c2 = arith.constant dense<2> : vector<4xindex>
  %offsets = arith.divui %even, %c2 : vector<4xindex>
  %mask = arith.constant dense<true> : vector<4xi1>
  %v = xegpu.load %ptr[%offsets], %mask
      : i64, vector<4xindex>, vector<4xi1> -> vector<4xf32>
  return %v : vector<4xf32>
}

// -----
// A signed remainder takes the sign of the element: [-1, 1, 3, 5] % 2 is
// [-1, 1, 1, 1]. Adding a step gives [-1, 2, 3, 4], which is not one run. No
// attribute is set.
// CHECK-LABEL: func.func @load_remsi_crosses_zero(
// CHECK: xegpu.load
// CHECK-NOT: contiguity
// CHECK-SAME: -> vector<4xf32>
func.func @load_remsi_crosses_zero(%ptr: i64) -> vector<4xf32> {
  %odd = arith.constant dense<[-1, 1, 3, 5]> : vector<4xindex>
  %c2 = arith.constant dense<2> : vector<4xindex>
  %rem = arith.remsi %odd, %c2 : vector<4xindex>
  %step = vector.step : vector<4xindex>
  %offsets = arith.addi %rem, %step : vector<4xindex>
  %mask = arith.constant dense<true> : vector<4xi1>
  %v = xegpu.load %ptr[%offsets], %mask
      : i64, vector<4xindex>, vector<4xi1> -> vector<4xf32>
  return %v : vector<4xf32>
}

// -----
// When 2 divides every element, the signed remainder is 0 for all of them,
// negative or not. A remainder is never negative, so the unsigned remainder
// keeps it 0. Adding a step gives one run of 4.
// CHECK-LABEL: func.func @load_remsi_exact(
// CHECK: xegpu.load
// CHECK-SAME: <{contiguity = 4 : i64}>
func.func @load_remsi_exact(%ptr: i64) -> vector<4xf32> {
  %even = arith.constant dense<[-2, 0, 2, 4]> : vector<4xindex>
  %c2 = arith.constant dense<2> : vector<4xindex>
  %rem = arith.remsi %even, %c2 : vector<4xindex>
  %unsigned = arith.remui %rem, %c2 : vector<4xindex>
  %step = vector.step : vector<4xindex>
  %offsets = arith.addi %unsigned, %step : vector<4xindex>
  %mask = arith.constant dense<true> : vector<4xi1>
  %v = xegpu.load %ptr[%offsets], %mask
      : i64, vector<4xindex>, vector<4xi1> -> vector<4xf32>
  return %v : vector<4xf32>
}

// -----
// Values known to be non-negative stay so through `x - c` for a constant
// `c <= 0`, and through `x & m` for a non-negative `m`. The unsigned ops after
// them keep their facts: both loads read one run of 4.
// CHECK-LABEL: func.func @load_unsigned_after_sub_and_andi(
// CHECK: xegpu.load
// CHECK-SAME: <{contiguity = 4 : i64}>
// CHECK: xegpu.load
// CHECK-SAME: <{contiguity = 4 : i64}>
func.func @load_unsigned_after_sub_and_andi(%ptr: i64)
    -> (vector<4xf32>, vector<4xf32>) {
  %step = vector.step : vector<4xindex>
  %cm2 = arith.constant dense<-2> : vector<4xindex>
  %c0 = arith.constant dense<0> : vector<4xindex>
  %c1 = arith.constant dense<1> : vector<4xindex>
  %c2 = arith.constant dense<2> : vector<4xindex>
  %shifted = arith.subi %step, %cm2 : vector<4xindex>
  %offsets0 = arith.divui %shifted, %c1 : vector<4xindex>
  %zero = arith.andi %step, %c0 : vector<4xindex>
  %rem = arith.remui %zero, %c2 : vector<4xindex>
  %offsets1 = arith.addi %rem, %step : vector<4xindex>
  %mask = arith.constant dense<true> : vector<4xi1>
  %v0 = xegpu.load %ptr[%offsets0], %mask
      : i64, vector<4xindex>, vector<4xi1> -> vector<4xf32>
  %v1 = xegpu.load %ptr[%offsets1], %mask
      : i64, vector<4xindex>, vector<4xi1> -> vector<4xf32>
  return %v0, %v1 : vector<4xf32>, vector<4xf32>
}

// -----
// `shrui` also reads -2 as 2^64 - 2 for a 64-bit index: [-2, 0, 2, 4] >> 1 is
// [2^63 - 1, 0, 1, 2]. No attribute is set.
// CHECK-LABEL: func.func @load_shrui_negative(
// CHECK: xegpu.load
// CHECK-NOT: contiguity
// CHECK-SAME: -> vector<4xf32>
func.func @load_shrui_negative(%ptr: i64) -> vector<4xf32> {
  %even = arith.constant dense<[-2, 0, 2, 4]> : vector<4xindex>
  %c1 = arith.constant dense<1> : vector<4xindex>
  %offsets = arith.shrui %even, %c1 : vector<4xindex>
  %mask = arith.constant dense<true> : vector<4xi1>
  %v = xegpu.load %ptr[%offsets], %mask
      : i64, vector<4xindex>, vector<4xi1> -> vector<4xf32>
  return %v : vector<4xf32>
}

// -----
// A pre-existing `contiguity` takes precedence: the analysis leaves it alone.
// CHECK-LABEL: func.func @user_attr_preserved(
// CHECK: xegpu.load
// CHECK-SAME: <{contiguity = 2 : i64}>
func.func @user_attr_preserved(%ptr: i64) -> vector<32xf32> {
  %offsets = vector.step : vector<32xindex>
  %mask = arith.constant dense<true> : vector<32xi1>
  %v = xegpu.load %ptr[%offsets], %mask <{contiguity = 2 : i64}>
      : i64, vector<32xindex>, vector<32xi1> -> vector<32xf32>
  return %v : vector<32xf32>
}
