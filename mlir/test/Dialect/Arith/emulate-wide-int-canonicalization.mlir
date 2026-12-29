// RUN: mlir-opt --arith-emulate-wide-int="widest-int-supported=32" --canonicalize %s | FileCheck %s

// Check that we can fold away the 'hi' part calculation when it is known to be zero.
//
// CHECK-LABEL: func @uitofp_i16_ext_f64
// CHECK-SAME:    ([[ARG:%.+]]: i16) -> f64
// CHECK:         [[EXT:%.+]] = arith.extui [[ARG]] : i16 to i32
// CHECK:         [[ORI:%.+]] = arith.ori [[EXT]], {{.*}} : i32
// CHECK:         [[FP:%.+]]  = arith.uitofp [[ORI]] : i32 to f64
// CHECK-NEXT:    return [[FP]] : f64
func.func @uitofp_i16_ext_f64(%a : i16) -> f64 {
  %ext = arith.extui %a : i16 to i64
  %c = arith.constant 1 : i64
  %or = arith.ori %ext, %c : i64
  %r = arith.uitofp %or : i64 to f64
  return %r : f64
}

// Check that shifting by zero does not introduce out-of-bounds shifts (which
// would produce poison). Deriving the shift amount via `arith.extui` prevents
// pre-conversion folding so the shift emulation patterns are exercised.
//
// CHECK-LABEL: func @shli_zero
// CHECK-SAME:    ([[ARG:%.+]]: vector<2xi32>) -> vector<2xi32>
// CHECK-DAG:     [[C1:%.+]]   = arith.constant 1 : i32
// CHECK-DAG:     [[C31:%.+]]  = arith.constant 31 : i32
// CHECK:         [[LOW:%.+]]  = vector.extract [[ARG]][0] : i32 from vector<2xi32>
// CHECK-NEXT:    [[HIGH:%.+]] = vector.extract [[ARG]][1] : i32 from vector<2xi32>
// CHECK-NEXT:    [[SHR1:%.+]] = arith.shrui [[LOW]], [[C1]] : i32
// CHECK-NEXT:    [[SHR2:%.+]] = arith.shrui [[SHR1]], [[C31]] : i32
// CHECK-NEXT:    [[RES1:%.+]] = arith.ori [[HIGH]], [[SHR2]] : i32
// CHECK-NEXT:    [[VEC:%.+]]  = vector.from_elements [[LOW]], [[RES1]] : vector<2xi32>
// CHECK-NEXT:    return [[VEC]] : vector<2xi32>
func.func @shli_zero(%a : i64) -> i64 {
  %c0 = arith.constant 0 : i32
  %sh = arith.extui %c0 : i32 to i64
  %r = arith.shli %a, %sh : i64
  return %r : i64
}

// CHECK-LABEL: func @shrui_zero
// CHECK-SAME:    ([[ARG:%.+]]: vector<2xi32>) -> vector<2xi32>
// CHECK-DAG:     [[C1:%.+]]   = arith.constant 1 : i32
// CHECK-DAG:     [[C31:%.+]]  = arith.constant 31 : i32
// CHECK:         [[LOW:%.+]]  = vector.extract [[ARG]][0] : i32 from vector<2xi32>
// CHECK-NEXT:    [[HIGH:%.+]] = vector.extract [[ARG]][1] : i32 from vector<2xi32>
// CHECK-NEXT:    [[SHL1:%.+]] = arith.shli [[HIGH]], [[C1]] : i32
// CHECK-NEXT:    [[SHL2:%.+]] = arith.shli [[SHL1]], [[C31]] : i32
// CHECK-NEXT:    [[RES0:%.+]] = arith.ori [[LOW]], [[SHL2]] : i32
// CHECK-NEXT:    [[VEC:%.+]]  = vector.from_elements [[RES0]], [[HIGH]] : vector<2xi32>
// CHECK-NEXT:    return [[VEC]] : vector<2xi32>
func.func @shrui_zero(%a : i64) -> i64 {
  %c0 = arith.constant 0 : i32
  %sh = arith.extui %c0 : i32 to i64
  %r = arith.shrui %a, %sh : i64
  return %r : i64
}

// CHECK-LABEL: func @shrsi_zero
// CHECK-SAME:    ([[ARG:%.+]]: vector<2xi32>) -> vector<2xi32>
// CHECK-DAG:     [[C1:%.+]]   = arith.constant 1 : i32
// CHECK-DAG:     [[C31:%.+]]  = arith.constant 31 : i32
// CHECK:         [[LOW:%.+]]  = vector.extract [[ARG]][0] : i32 from vector<2xi32>
// CHECK-NEXT:    [[HIGH:%.+]] = vector.extract [[ARG]][1] : i32 from vector<2xi32>
// CHECK-NEXT:    [[SHL1:%.+]] = arith.shli [[HIGH]], [[C1]] : i32
// CHECK-NEXT:    [[SHL2:%.+]] = arith.shli [[SHL1]], [[C31]] : i32
// CHECK-NEXT:    [[RES0:%.+]] = arith.ori [[LOW]], [[SHL2]] : i32
// CHECK-NEXT:    [[VEC:%.+]]  = vector.from_elements [[RES0]], [[HIGH]] : vector<2xi32>
// CHECK-NEXT:    return [[VEC]] : vector<2xi32>
func.func @shrsi_zero(%a : i64) -> i64 {
  %c0 = arith.constant 0 : i32
  %sh = arith.extui %c0 : i32 to i64
  %r = arith.shrsi %a, %sh : i64
  return %r : i64
}
