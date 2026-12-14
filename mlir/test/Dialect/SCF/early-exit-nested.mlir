// RUN: mlir-opt %s | mlir-opt | FileCheck %s
// RUN: mlir-opt %s -convert-scf-to-cf | FileCheck %s --check-prefix=CF

// Exits propagate through three nested ifs and an inner loop, targeting both
// loops, with different payload types per loop.
// CHECK-LABEL: func.func @deep(
// CHECK: %[[R:.*]]:2 = scf.loop token(%[[O:.*]]) iter_args(%[[A:.*]] = %{{.*}}) : i32 -> i32, f32 {
// CHECK:   scf.loop token(%[[I:.*]]) iter_args(%[[B:.*]] = %{{.*}}) : f32 {
// CHECK:     scf.if
// CHECK:       scf.if
// CHECK:         scf.if
// CHECK:           scf.break [%[[O]]] %[[A]], %[[B]] : i32, f32
// CHECK:         } else {
// CHECK:           scf.continue [%[[O]]] %[[A]] : i32
// CHECK:         scf.continue [%[[I]]] %[[B]] : f32
// CHECK:     scf.break [%[[I]]]
// CHECK:   scf.continue [%[[O]]] %[[A]] : i32
// CHECK: return %[[R]]#0, %[[R]]#1 : i32, f32
// CF-LABEL: func.func @deep(
// CF-NOT: scf.
// CF: cf.br ^[[OUTER:bb[0-9]+]](%{{.*}} : i32)
// CF: ^[[OUTER]](%[[A:.*]]: i32):
// CF-NEXT: cf.br ^[[INNER:bb[0-9]+]](%{{.*}} : f32)
// CF-NEXT: ^[[INNER]](%[[B:.*]]: f32):
// CF: cf.cond_br
// CF: cf.cond_br
// CF: cf.cond_br
// CF: cf.br ^[[EXIT:bb[0-9]+]](%[[A]], %[[B]] : i32, f32)
// CF: cf.br ^[[OUTER]](%[[A]] : i32)
// CF: cf.br ^[[INNER]](%[[B]] : f32)
// CF: cf.br ^[[OUTER]](%[[A]] : i32)
// CF: ^[[EXIT]](%[[X:.*]]: i32, %[[Y:.*]]: f32):
// CF-NEXT: return %[[X]], %[[Y]] : i32, f32
func.func @deep(%c: i1, %x: i32, %f: f32) -> (i32, f32) {
  %r:2 = scf.loop token(%o) iter_args(%a = %x) : i32 -> i32, f32 {
    scf.loop token(%i) iter_args(%b = %f) : f32 {
      scf.if %c {
        scf.if %c {
          scf.if %c {
            scf.break [%o] %a, %b : i32, f32
          } else {
            scf.continue [%o] %a : i32
          }
          scf.continue [%i] %b : f32
        }
      }
      scf.break [%i]
    }
    scf.continue [%o] %a : i32
  }
  return %r#0, %r#1 : i32, f32
}
