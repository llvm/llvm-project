// RUN: mlir-opt %s -split-input-file -deduplicate-emitc-includes | FileCheck %s

/// Positive tests

/// Remove only repeated headers, retaining the first occurrence in place.
// CHECK-LABEL: module @duplicate_headers {
// CHECK-NEXT: emitc.include <"string">
// CHECK-NEXT: emitc.include <"map">
// CHECK-NEXT: emitc.include <"math.h">
// CHECK-NEXT: }
module @duplicate_headers {
  emitc.include <"string">
  emitc.include <"map">
  emitc.include <"string">
  emitc.include <"string">
  emitc.include <"math.h">
  emitc.include <"map">
}

// -----

/// Negative tests (pass leaves IR unchanged)

/// Modules without includes are left unchanged.
// CHECK-LABEL: module @no_headers {
// CHECK-NOT:     emitc.include
// CHECK-NOT:     include
// CHECK-NEXT:  }
module @no_headers {
}

// -----

/// Unique headers keep their original order.
// CHECK-LABEL: module @unique_headers {
// CHECK-NEXT: emitc.include <"string">
// CHECK-NEXT: emitc.include <"map">
// CHECK-NEXT: }
module @unique_headers {
  emitc.include <"string">
  emitc.include <"map">
}
// -----

/// Only direct standard includes participate in cleanup. User-provided quoted
/// and nested includes neither suppress a module header nor get deduplicated.
// CHECK-LABEL: module @outer {
// CHECK-NEXT:    emitc.include "map"
// CHECK-NEXT:    emitc.include "map"
// CHECK-NEXT:    emitc.func @local() {
// CHECK-NEXT:      include <"map">
// CHECK-NEXT:      include <"map">
// CHECK-NEXT:      return
// CHECK-NEXT:    }
// CHECK-NEXT:    emitc.include <"map">
// CHECK-NEXT:    emitc.file "other" {
// CHECK-NEXT:      include <"map">
// CHECK-NEXT:      include <"map">
// CHECK-NEXT:    }
// CHECK-NEXT:    module @inner {
// CHECK-NEXT:      emitc.include <"map">
// CHECK-NEXT:      emitc.include <"map">
// CHECK-NEXT:    }
// CHECK-NEXT:  }
module @outer {
  emitc.include "map"
  emitc.include "map"
  emitc.func @local() {
    emitc.include <"map">
    emitc.include <"map">
    emitc.return
  }
  emitc.include <"map">
  emitc.file "other" {
    emitc.include <"map">
    emitc.include <"map">
  }
  // Deduplication is intended to run after header insertion in the same
  // module pass pipeline. This test assumes insertion ran on @outer and runs
  // deduplication there. Headers inserted in @inner would be deduplicated by
  // running that pipeline on @inner.
  module @inner {
    emitc.include <"map">
    emitc.include <"map">
  }
  emitc.include <"map">
}
