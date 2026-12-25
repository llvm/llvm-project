
// RUN: mlir-opt -allow-unregistered-dialect -test-scf-for-utils=test-replace-with-new-yields -mlir-disable-threading %s | FileCheck %s

func.func @doubleup(%lb: index, %ub: index, %step: index, %extra_arg: f32) -> f32 {
  %0 = scf.for %i = %lb to %ub step %step iter_args(%iter = %extra_arg) -> (f32) {
    %1 = arith.addf %iter, %iter : f32
    scf.yield %1: f32
  }
  return %0: f32
}
// CHECK-LABEL: func @doubleup
//  CHECK-SAME:   %[[ARG:[a-zA-Z0-9]+]]: f32
//       CHECK:   %[[NEWLOOP:.+]]:2 = scf.for
//  CHECK-SAME:       iter_args(%[[INIT1:.+]] = %[[ARG]], %[[INIT2:.+]] = %[[ARG]]
//       CHECK:     %[[DOUBLE:.+]] = arith.addf %[[INIT1]], %[[INIT1]]
//       CHECK:     %[[DOUBLE2:.+]] = arith.addf %[[DOUBLE]], %[[DOUBLE]]
//       CHECK:     scf.yield %[[DOUBLE]], %[[DOUBLE2]]
//       CHECK:   return %[[NEWLOOP]]#0

// -----

func.func @unsigned_loop(%lb: i32, %ub: i32, %step: i32,
                         %extra_arg: f32) -> f32 {
  %0 = scf.for unsigned %i = %lb to %ub step %step
      iter_args(%iter = %extra_arg) -> (f32) : i32 {
    %1 = arith.addf %iter, %iter : f32
    scf.yield %1 : f32
  } {test.marker}
  return %0 : f32
}
// CHECK-LABEL: func @unsigned_loop
// CHECK-SAME: %[[ARG:[a-zA-Z0-9]+]]: f32
// CHECK: %[[NEWLOOP:.+]]:2 = scf.for unsigned
// CHECK-SAME: iter_args(%[[INIT1:.+]] = %[[ARG]], %[[INIT2:.+]] = %[[ARG]]
// CHECK: arith.addf %[[INIT1]], %[[INIT1]]
// CHECK: scf.yield
// CHECK-NEXT: } {test.marker, "test.trip-count" = "none"}
// CHECK: return %[[NEWLOOP]]#0

// -----

func.func @doubleup_while(%c: i1, %extra_arg: f32) -> f32 {
  %0 = scf.while (%before = %extra_arg) : (f32) -> f32 {
    scf.condition(%c) %before : f32
  } do {
  ^bb0(%after: f32):
    %1 = arith.addf %after, %after : f32
    scf.yield %1: f32
  } attributes {test.marker}
  return %0: f32
}
// CHECK-LABEL: func @doubleup_while
//  CHECK-SAME:   %[[C:[a-zA-Z0-9]+]]: i1
//  CHECK-SAME:   %[[ARG:[a-zA-Z0-9]+]]: f32
//       CHECK:   %[[NEWLOOP:.+]]:2 = scf.while
//  CHECK-SAME:       (%[[BEFORE1:.+]] = %[[ARG]], %[[BEFORE2:.+]] = %[[ARG]]
//       CHECK:     scf.condition(%[[C]]) %[[BEFORE1]], %[[BEFORE2]]
//       CHECK:   } do {
//       CHECK:   ^bb0(%[[AFTER1:.+]]: f32, %[[AFTER2:.+]]: f32
//       CHECK:     %[[DOUBLE:.+]] = arith.addf %[[AFTER1]], %[[AFTER1]]
//       CHECK:     %[[DOUBLE2:.+]] = arith.addf %[[DOUBLE]], %[[DOUBLE]]
//       CHECK:     scf.yield %[[DOUBLE]], %[[DOUBLE2]]
//  CHECK-NEXT:   } attributes {test.marker, "test.trip-count" = "none"}
//       CHECK:   return %[[NEWLOOP]]#0

// -----

func.func @while_different_before_after_types(%c: i1, %i: i32, %extra_arg: f32) -> (i32, i32, f32) {
  %0:2 = scf.while (%before = %extra_arg) : (f32) -> (i32, i32) {
    %u = arith.addf %before, %extra_arg : f32
    scf.condition(%c) %i, %i : i32, i32
  } do {
  ^bb0(%after1: i32, %after2: i32):
    %1 = arith.addf %extra_arg, %extra_arg : f32
    scf.yield %1 : f32
  }
  return %0#0, %0#1, %extra_arg : i32, i32, f32
}
// CHECK-LABEL: func @while_different_before_after_types
//  CHECK-SAME:   %[[C:[a-zA-Z0-9]+]]: i1
//  CHECK-SAME:   %[[I:[a-zA-Z0-9]+]]: i32
//  CHECK-SAME:   %[[ARG:[a-zA-Z0-9]+]]: f32
//       CHECK:   %[[NEWLOOP:.+]]:3 = scf.while
//  CHECK-SAME:       (%[[BEFORE1:.+]] = %[[ARG]], %[[BEFORE2:.+]] = %[[ARG]])
//  CHECK-SAME:       : (f32, f32) -> (i32, i32, f32)
//       CHECK:     arith.addf %[[BEFORE1]], %[[BEFORE2]] : f32
//       CHECK:     scf.condition(%[[C]]) %[[I]], %[[I]], %[[BEFORE2]] : i32, i32, f32
//       CHECK:   } do {
//       CHECK:   ^bb0(%{{.+}}: i32, %{{.+}}: i32, %[[AFTER3:.+]]: f32):
//       CHECK:     %[[DOUBLE:.+]] = arith.addf %[[AFTER3]], %[[AFTER3]] : f32
//       CHECK:     %[[DOUBLE2:.+]] = arith.addf %[[DOUBLE]], %[[DOUBLE]] : f32
//       CHECK:     scf.yield %[[DOUBLE]], %[[DOUBLE2]] : f32, f32
//       CHECK:   return %[[NEWLOOP]]#0, %[[NEWLOOP]]#1, %[[ARG]] : i32, i32, f32
