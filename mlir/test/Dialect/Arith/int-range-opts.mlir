// RUN: mlir-opt -int-range-optimizations --split-input-file %s | FileCheck %s

// CHECK-LABEL: func @test
//       CHECK:   %[[C:.*]] = arith.constant false
//       CHECK:   return %[[C]]
func.func @test() -> i1 {
  %cst1 = arith.constant -1 : index
  %0 = test.with_bounds < umin = 0 : index, umax = 0x7fffffffffffffff : index, smin = 0 : index, smax = 0x7fffffffffffffff : index > : index
  %1 = arith.cmpi eq, %0, %cst1 : index
  return %1: i1
}

// -----

// CHECK-LABEL: func @test
//       CHECK:   %[[C:.*]] = arith.constant true
//       CHECK:   return %[[C]]
func.func @test() -> i1 {
  %cst1 = arith.constant -1 : index
  %0 = test.with_bounds < umin = 0 : index, umax = 0x7fffffffffffffff : index, smin = 0 : index, smax = 0x7fffffffffffffff : index > : index
  %1 = arith.cmpi ne, %0, %cst1 : index
  return %1: i1
}

// -----


// CHECK-LABEL: func @test
//       CHECK:   %[[C:.*]] = arith.constant true
//       CHECK:   return %[[C]]
func.func @test() -> i1 {
  %cst = arith.constant 0 : index
  %0 = test.with_bounds < umin = 0 : index, umax = 0x7fffffffffffffff : index, smin = 0 : index, smax = 0x7fffffffffffffff : index > : index
  %1 = arith.cmpi sge, %0, %cst : index
  return %1: i1
}

// -----

// CHECK-LABEL: func @test
//       CHECK:   %[[C:.*]] = arith.constant false
//       CHECK:   return %[[C]]
func.func @test() -> i1 {
  %cst = arith.constant 0 : index
  %0 = test.with_bounds < umin = 0 : index, umax = 0x7fffffffffffffff : index, smin = 0 : index, smax = 0x7fffffffffffffff : index > : index
  %1 = arith.cmpi slt, %0, %cst : index
  return %1: i1
}

// -----


// CHECK-LABEL: func @test
//       CHECK:   %[[C:.*]] = arith.constant true
//       CHECK:   return %[[C]]
func.func @test() -> i1 {
  %cst1 = arith.constant -1 : index
  %0 = test.with_bounds < umin = 0 : index, umax = 0x7fffffffffffffff : index, smin = 0 : index, smax = 0x7fffffffffffffff : index > : index
  %1 = arith.cmpi sgt, %0, %cst1 : index
  return %1: i1
}

// -----

// CHECK-LABEL: func @test
//       CHECK:   %[[C:.*]] = arith.constant false
//       CHECK:   return %[[C]]
func.func @test() -> i1 {
  %cst1 = arith.constant -1 : index
  %0 = test.with_bounds < umin = 0 : index, umax = 0x7fffffffffffffff : index, smin = 0 : index, smax = 0x7fffffffffffffff : index > : index
  %1 = arith.cmpi sle, %0, %cst1 : index
  return %1: i1
}

// -----

// CHECK-LABEL: func @test
// CHECK: test.reflect_bounds <umin = 0 : ui8, umax = 24 : ui8, smin = 0 : si8, smax = 24 : si8>
func.func @test() -> i8 {
  %cst1 = arith.constant 1 : i8
  %i8val = test.with_bounds < umin = 0 : i8, umax = 12 : i8, smin = 0 : i8, smax = 12 : i8 > : i8
  %shifted = arith.shli %i8val, %cst1 : i8
  %1 = test.reflect_bounds %shifted : i8
  return %1: i8
}

// -----

// CHECK-LABEL: func @test
// CHECK: test.reflect_bounds <umin = 0 : ui8, umax = 254 : ui8, smin = -128 : si8, smax = 127 : si8>
func.func @test() -> i8 {
  %cst1 = arith.constant 1 : i8
  %i8val = test.with_bounds < umin = 0 : i8, umax = 127 : i8, smin = 0 : i8, smax = 127 : i8 > : i8
  %shifted = arith.shli %i8val, %cst1 : i8
  %1 = test.reflect_bounds %shifted : i8
  return %1: i8
}

// -----

// CHECK-LABEL: func @trivial_rem
// CHECK: [[val:%.+]] = test.with_bounds
// CHECK: return [[val]]
func.func @trivial_rem() -> i8 {
  %c64 = arith.constant 64 : i8
  %val = test.with_bounds < umin = 0 : ui8, umax = 63 : ui8, smin = 0 : si8, smax = 63 : si8 > : i8
  %mod = arith.remsi %val, %c64 : i8
  return %mod : i8
}

// -----

// CHECK-LABEL: func @trivial_remui_sign_bit_set_modulus
// CHECK: [[val:%.+]] = test.with_bounds
// CHECK-NEXT: return [[val]]
func.func @trivial_remui_sign_bit_set_modulus() -> i8 {
  // The i8 bit pattern for -56 represents 200 when interpreted as unsigned.
  %c200 = arith.constant -56 : i8
  %val = test.with_bounds < umin = 0 : ui8, umax = 63 : ui8, smin = 0 : si8, smax = 63 : si8 > : i8
  %mod = arith.remui %val, %c200 : i8
  return %mod : i8
}

// -----

// CHECK-LABEL: func @trivial_remui_sign_bit_set_range
// CHECK: [[val:%.+]] = test.with_bounds
// CHECK-NEXT: return [[val]]
func.func @trivial_remui_sign_bit_set_range() -> i8 {
  %c200 = arith.constant -56 : i8
  %val = test.with_bounds < umin = 128 : ui8, umax = 199 : ui8, smin = -128 : si8, smax = -57 : si8 > : i8
  %mod = arith.remui %val, %c200 : i8
  return %mod : i8
}

// -----

// CHECK-LABEL: func @non_trivial_remui_index_sign_bit_set_modulus
// CHECK: arith.remui
func.func @non_trivial_remui_index_sign_bit_set_modulus(%arg: index) -> index {
  %mask = arith.constant 255 : index
  // This is 2^63 + 3 as an unsigned 64-bit value, but truncates to 3 when
  // index is lowered to 32 bits.
  %divisor = arith.constant -9223372036854775805 : index
  %val = arith.andi %arg, %mask : index
  %mod = arith.remui %val, %divisor : index
  return %mod : index
}

// -----

// CHECK-LABEL: func @non_const_rhs
// CHECK: [[mod:%.+]] = arith.remui
// CHECK: return [[mod]]
func.func @non_const_rhs() -> i8 {
  %c64 = arith.constant 64 : i8
  %val = test.with_bounds < umin = 0 : ui8, umax = 2 : ui8, smin = 0 : si8, smax = 2 : si8 > : i8
  %rhs = test.with_bounds < umin = 63 : ui8, umax = 64 : ui8, smin = 63 : si8, smax = 64 : si8 > : i8
  %mod = arith.remui %val, %rhs : i8
  return %mod : i8
}

// -----

// CHECK-LABEL: func @wraps
// CHECK: [[mod:%.+]] = arith.remsi
// CHECK: return [[mod]]
func.func @wraps() -> i8 {
  %c64 = arith.constant 64 : i8
  %val = test.with_bounds < umin = 63 : ui8, umax = 65 : ui8, smin = 63 : si8, smax = 65 : si8 > : i8
  %mod = arith.remsi %val, %c64 : i8
  return %mod : i8
}

// -----

// CHECK-LABEL: @analysis_crash
func.func @analysis_crash(%arg0: i32, %arg1: tensor<128xi1>) -> tensor<128xi64> {
  %c0_i32 = arith.constant 0 : i32
  %cst = arith.constant dense<-1> : tensor<128xi32>
  %splat = tensor.splat %arg0 : tensor<128xi32>
  %0 = scf.for %arg2 = %c0_i32 to %arg0 step %arg0 iter_args(%arg3 = %splat) -> (tensor<128xi32>)  : i32 {
    scf.yield %arg3 : tensor<128xi32>
  }
  %1 = arith.select %arg1, %0#0, %cst : tensor<128xi1>, tensor<128xi32>
  // Make sure the analysis doesn't crash when materializing the range as a tensor constant.
  %2 = arith.extsi %1 : tensor<128xi32> to tensor<128xi64>
  return %2 : tensor<128xi64>
}

// -----

// Regression test: block args whose values come from multiple predecessors
// (some of which are dead) must not be incorrectly replaced with a constant
// from a different block arg whose storage was freed by dead-arg elimination
// between pattern applications. Here %result depends on %cond and must not be
// replaced. (https://github.com/llvm/llvm-project/issues/137281)

// CHECK-LABEL: func @no_miscompile_block_arg_address_reuse
// CHECK: cf.cond_br %[[COND:.*]], ^bb5, ^bb6
// CHECK: ^bb7([[RESULT:%.*]]: i64):
// CHECK-NEXT: vector.print [[RESULT]] : i64
func.func @no_miscompile_block_arg_address_reuse(%cond: i1) {
  %false = arith.constant false
  %c4 = arith.constant 4 : i64
  %c99 = arith.constant 99 : i64
  cf.cond_br %false, ^bb1, ^bb2
^bb1:
  cf.br ^bb3(%c4, %c99 : i64, i64)
^bb2:
  cf.br ^bb3(%c4, %c99 : i64, i64)
^bb3(%a: i64, %b: i64):
  "test.use"(%a) : (i64) -> ()
  cf.br ^bb4
^bb4:
  cf.cond_br %cond, ^bb5, ^bb6
^bb5:
  %c333 = arith.constant 333 : i64
  cf.br ^bb7(%c333 : i64)
^bb6:
  %c444 = arith.constant 444 : i64
  cf.br ^bb7(%c444 : i64)
^bb7(%result: i64):
  vector.print %result : i64
  return
}

// -----

// CHECK-LABEL:   func.func @dense_resource_branch(
// CHECK-SAME:      %[[ARG0:.*]]: i1) -> vector<4xi32> {
// CHECK:           %[[CONSTANT_0:.*]] = arith.constant dense_resource<blob1> : vector<4xi32>
// CHECK:           %[[CONSTANT_1:.*]] = arith.constant dense<5> : vector<4xi32>
// CHECK:           %[[IF_0:.*]] = scf.if %[[ARG0]] -> (vector<4xi32>) {
// CHECK:             scf.yield %[[CONSTANT_0]] : vector<4xi32>
// CHECK:           } else {
// CHECK:             scf.yield %[[CONSTANT_1]] : vector<4xi32>
// CHECK:           }
// CHECK:           return %[[IF_0]] : vector<4xi32>
// CHECK:         }
func.func @dense_resource_branch(%condition: i1) -> vector<4xi32> {
  %resource = arith.constant dense_resource<blob1> : vector<4xi32>
  %five = arith.constant dense<5> : vector<4xi32>
  %result = scf.if %condition -> vector<4xi32> {
    scf.yield %resource : vector<4xi32>
  } else {
    scf.yield %five : vector<4xi32>
  }
  return %result : vector<4xi32>
}

{-#
  dialect_resources: {
    builtin: {
      blob1: "0x04000000010000000200000003000000FFFFFFFF"
    }
  }
#-}

// -----

// The result of `scf.parallel` is not known to the analysis, so the `scf.if`
// must not be folded to the constant yielded by its other branch.

// CHECK-LABEL: func @parallel_result_unknown
// CHECK: %[[SUM:.*]] = scf.parallel
// CHECK: %[[RES:.*]] = scf.if
// CHECK: scf.yield %[[SUM]]
// CHECK: return %[[RES]]
func.func @parallel_result_unknown(%cond: i1, %x: i32) -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0 : i32
  %sum = scf.parallel (%i) = (%c0) to (%c1) step (%c1) init (%zero) -> i32 {
    scf.reduce(%x : i32) {
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      scf.reduce.return %s : i32
    }
  }
  %r = scf.if %cond -> i32 {
    scf.yield %zero : i32
  } else {
    scf.yield %sum : i32
  }
  return %r : i32
}

// -----

// The same applies to the result of `scf.forall`.

// CHECK-LABEL: func @forall_result_unknown
// CHECK: %[[OUT:.*]] = scf.forall
// CHECK: %[[RES:.*]] = scf.if
// CHECK: scf.yield %[[OUT]]
// CHECK: return %[[RES]]
func.func @forall_result_unknown(%cond: i1, %x: tensor<1xi32>, %init: tensor<8xi32>) -> tensor<8xi32> {
  %zero = arith.constant dense<0> : tensor<8xi32>
  %out = scf.forall (%i) in (8) shared_outs(%o = %init) -> tensor<8xi32> {
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %x into %o[%i] [1] [1] : tensor<1xi32> into tensor<8xi32>
    }
  }
  %r = scf.if %cond -> tensor<8xi32> {
    scf.yield %zero : tensor<8xi32>
  } else {
    scf.yield %out : tensor<8xi32>
  }
  return %r : tensor<8xi32>
}
