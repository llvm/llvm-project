// RUN: mlir-opt %s -split-input-file -loop-invariant-code-motion | FileCheck %s

// Loop-invariant code motion moves an op out of a loop only when the op is
// speculatable and has no memory effect, which is what the Pure trait declares.
// Each function below puts ops with loop-invariant operands in a loop and
// checks that they end up before the loop, whose body is left empty.

// CHECK-LABEL: func.func @convert_float_to_tf32
// CHECK-SAME:  (%[[SRC:.+]]: f32, %[[N:.+]]: index)
// CHECK:       nvvm.convert.float.to.tf32 %[[SRC]]
// CHECK:       scf.for %{{.+}} = %{{.+}} to %[[N]] step %{{.+}} {
// CHECK-NEXT:  }
func.func @convert_float_to_tf32(%src: f32, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    %0 = nvvm.convert.float.to.tf32 %src rnd = <rn>
  }
  return
}

// -----

// CHECK-LABEL: func.func @convert_f32x2
// CHECK-SAME:  (%[[A:.+]]: f32, %[[B:.+]]: f32, %[[N:.+]]: index)
// CHECK:       nvvm.convert.f32x2.to.f4x2 %[[A]], %[[B]]
// CHECK:       nvvm.convert.f32x2.to.f6x2 %[[A]], %[[B]]
// CHECK:       nvvm.convert.f32x2.to.f8x2 %[[A]], %[[B]]
// CHECK:       nvvm.convert.f32x2.to.s2f6x2 %[[A]], %[[B]]
// CHECK:       scf.for %{{.+}} = %{{.+}} to %[[N]] step %{{.+}} {
// CHECK-NEXT:  }
func.func @convert_f32x2(%a: f32, %b: f32, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    %0 = nvvm.convert.f32x2.to.f4x2 %a, %b : i8 (f4E2M1FN)
    %1 = nvvm.convert.f32x2.to.f6x2 %a, %b : i16 (f6E2M3FN)
    %2 = nvvm.convert.f32x2.to.f8x2 %a, %b rnd = <rn> sat = <satfinite> : i16 (f8E4M3FN)
    %3 = nvvm.convert.f32x2.to.s2f6x2 %a, %b : i16
  }
  return
}

// -----

// CHECK-LABEL: func.func @convert_16_bit_x2
// CHECK-SAME:  (%[[H:.+]]: vector<2xf16>, %[[BH:.+]]: vector<2xbf16>, %[[N:.+]]: index)
// CHECK:       nvvm.convert.f16x2.to.f4x2 %[[H]]
// CHECK:       nvvm.convert.bf16x2.to.f4x2 %[[BH]]
// CHECK:       nvvm.convert.f16x2.to.f6x2 %[[H]]
// CHECK:       nvvm.convert.bf16x2.to.f6x2 %[[BH]]
// CHECK:       nvvm.convert.f16x2.to.f8x2 %[[H]]
// CHECK:       nvvm.convert.bf16x2.to.f8x2 %[[BH]]
// CHECK:       nvvm.convert.bf16x2.to.s2f6x2 %[[BH]]
// CHECK:       scf.for %{{.+}} = %{{.+}} to %[[N]] step %{{.+}} {
// CHECK-NEXT:  }
func.func @convert_16_bit_x2(%h: vector<2xf16>, %bh: vector<2xbf16>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    %0 = nvvm.convert.f16x2.to.f4x2 %h : vector<2xf16> -> i8 (f4E2M1FN)
    %1 = nvvm.convert.bf16x2.to.f4x2 %bh : vector<2xbf16> -> i8 (f4E2M1FN)
    %2 = nvvm.convert.f16x2.to.f6x2 %h : vector<2xf16> -> i16 (f6E2M3FN)
    %3 = nvvm.convert.bf16x2.to.f6x2 %bh : vector<2xbf16> -> i16 (f6E2M3FN)
    %4 = nvvm.convert.f16x2.to.f8x2 %h : vector<2xf16> -> i16 (f8E4M3FN)
    %5 = nvvm.convert.bf16x2.to.f8x2 %bh rnd = <rz> : vector<2xbf16> -> i16 (f8E8M0FNU)
    %6 = nvvm.convert.bf16x2.to.s2f6x2 %bh : vector<2xbf16> -> i16
  }
  return
}

// -----

// CHECK-LABEL: func.func @convert_to_16_bit_x2
// CHECK-SAME:  (%[[P:.+]]: vector<2xi8>, %[[Q:.+]]: i8, %[[N:.+]]: index)
// CHECK:       nvvm.convert.f8x2.to.f16x2 %[[P]]
// CHECK:       nvvm.convert.f8x2.to.bf16x2 %[[P]]
// CHECK:       nvvm.convert.f6x2.to.f16x2 %[[P]]
// CHECK:       nvvm.convert.f6x2.to.bf16x2 %[[P]]
// CHECK:       nvvm.convert.f4x2.to.f16x2 %[[Q]]
// CHECK:       nvvm.convert.f4x2.to.bf16x2 %[[Q]]
// CHECK:       nvvm.convert.s2f6x2.to.bf16x2 %[[P]]
// CHECK:       scf.for %{{.+}} = %{{.+}} to %[[N]] step %{{.+}} {
// CHECK-NEXT:  }
func.func @convert_to_16_bit_x2(%p: vector<2xi8>, %q: i8, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    %0 = nvvm.convert.f8x2.to.f16x2 %p : vector<2xi8> (f8E4M3FN) -> vector<2xf16>
    %1 = nvvm.convert.f8x2.to.bf16x2 %p : vector<2xi8> (f8E8M0FNU) -> vector<2xbf16>
    %2 = nvvm.convert.f6x2.to.f16x2 %p : vector<2xi8> (f6E2M3FN) -> vector<2xf16>
    %3 = nvvm.convert.f6x2.to.bf16x2 %p : vector<2xi8> (f6E2M3FN) -> vector<2xbf16>
    %4 = nvvm.convert.f4x2.to.f16x2 %q : i8 (f4E2M1FN) -> vector<2xf16>
    %5 = nvvm.convert.f4x2.to.bf16x2 %q : i8 (f4E2M1FN) -> vector<2xbf16>
    %6 = nvvm.convert.s2f6x2.to.bf16x2 %p : vector<2xi8> -> vector<2xbf16>
  }
  return
}

// -----

// CHECK-LABEL: func.func @dot_accumulate
// CHECK-SAME:  (%[[A:.+]]: vector<4xi8>, %[[B:.+]]: vector<4xi8>, %[[C:.+]]: i32, %[[D:.+]]: vector<2xi16>, %[[N:.+]]: index)
// CHECK:       nvvm.dot.accumulate.4way %[[A]] <signed>, %[[B]] <signed>, %[[C]]
// CHECK:       nvvm.dot.accumulate.2way %[[D]] <signed>, %[[B]] <signed>, %[[C]]
// CHECK:       scf.for %{{.+}} = %{{.+}} to %[[N]] step %{{.+}} {
// CHECK-NEXT:  }
func.func @dot_accumulate(%a: vector<4xi8>, %b: vector<4xi8>, %c: i32, %d: vector<2xi16>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    %0 = nvvm.dot.accumulate.4way %a <signed>, %b <signed>, %c : vector<4xi8>, vector<4xi8>
    %1 = nvvm.dot.accumulate.2way %d <signed>, %b <signed>, %c, b_hi = false : vector<2xi16>, vector<4xi8>
  }
  return
}
