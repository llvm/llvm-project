// RUN: fir-opt --flang-algebraic-simplification %s | FileCheck %s
// RUN: fir-opt --flang-algebraic-simplification="keep-negative-complex-powi=false" %s | FileCheck %s --check-prefix=ALL --implicit-check-not=complex.powi

// A complex power with a negative constant exponent stays a power. The other
// powers are still simplified.

// CHECK-LABEL: func.func @negative_exponent(
// CHECK: %[[C:.*]] = arith.constant -2 : i32
// CHECK: complex.powi %{{.*}}, %[[C]] fastmath<contract> : complex<f64>, i32
// CHECK-NOT: complex.div
// CHECK: return
// ALL-LABEL: func.func @negative_exponent(
// ALL: %[[MUL:.*]] = complex.mul
// ALL: complex.div %{{.*}}, %[[MUL]]
func.func @negative_exponent(%a: !fir.ref<complex<f64>>, %b: !fir.ref<complex<f64>>) {
  %c = arith.constant -2 : i32
  %0 = fir.load %b : !fir.ref<complex<f64>>
  %1 = complex.powi %0, %c fastmath<contract> : complex<f64>, i32
  fir.store %1 to %a : !fir.ref<complex<f64>>
  return
}

// CHECK-LABEL: func.func @negative_i64_exponent(
// CHECK: %[[C:.*]] = arith.constant -3 : i64
// CHECK: complex.powi %{{.*}}, %[[C]] : complex<f32>, i64
// CHECK-NOT: complex.div
// CHECK: return
func.func @negative_i64_exponent(%a: !fir.ref<complex<f32>>, %b: !fir.ref<complex<f32>>) {
  %c = arith.constant -3 : i64
  %0 = fir.load %b : !fir.ref<complex<f32>>
  %1 = complex.powi %0, %c : complex<f32>, i64
  fir.store %1 to %a : !fir.ref<complex<f32>>
  return
}

// The exponent only becomes a constant during the simplification.
// CHECK-LABEL: func.func @folded_negative_exponent(
// CHECK: complex.powi
// CHECK-NOT: complex.div
// CHECK: return
func.func @folded_negative_exponent(%a: !fir.ref<complex<f64>>, %b: !fir.ref<complex<f64>>) {
  %c = arith.constant -2 : i8
  %e = fir.convert %c : (i8) -> i32
  %0 = fir.load %b : !fir.ref<complex<f64>>
  %1 = complex.powi %0, %e fastmath<contract> : complex<f64>, i32
  fir.store %1 to %a : !fir.ref<complex<f64>>
  return
}

// The power is kept in an OpenACC compute region as well.
// CHECK-LABEL: func.func @acc_region(
// CHECK: acc.serial
// CHECK: complex.powi
// CHECK-NOT: complex.div
// CHECK: return
func.func @acc_region(%a: !fir.ref<complex<f64>>, %b: !fir.ref<complex<f64>>) {
  %c = arith.constant -2 : i32
  acc.serial {
    %0 = fir.load %b : !fir.ref<complex<f64>>
    %1 = complex.powi %0, %c fastmath<contract> : complex<f64>, i32
    fir.store %1 to %a : !fir.ref<complex<f64>>
    acc.yield
  }
  return
}

// CHECK-LABEL: func.func @other_powers(
// CHECK-NOT: powi
// CHECK: complex.mul
// CHECK: arith.divf
// CHECK-NOT: powi
// CHECK: return
func.func @other_powers(%a: !fir.ref<complex<f64>>, %b: !fir.ref<complex<f64>>, %r: !fir.ref<f64>) {
  %c2 = arith.constant 2 : i32
  %c0 = arith.constant 0 : i32
  %cm2 = arith.constant -2 : i32
  %0 = fir.load %b : !fir.ref<complex<f64>>
  %1 = complex.powi %0, %c2 : complex<f64>, i32
  fir.store %1 to %a : !fir.ref<complex<f64>>
  %2 = complex.powi %0, %c0 : complex<f64>, i32
  fir.store %2 to %a : !fir.ref<complex<f64>>
  %3 = fir.load %r : !fir.ref<f64>
  %4 = math.fpowi %3, %cm2 : f64, i32
  fir.store %4 to %r : !fir.ref<f64>
  return
}
