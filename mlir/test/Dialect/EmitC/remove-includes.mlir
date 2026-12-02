// RUN: mlir-opt --split-input-file --remove-emitc-includes %s | FileCheck %s

/// Tests removing top-level and standard includes

// CHECK-NOT:   emitc.include
// CHECK-LABEL: func.func @emitc_include() {
// CHECK-NOT:     emitc.include
// CHECK-NEXT:    return

emitc.include "local.h"
emitc.include <"vector">

func.func @emitc_include() {
  emitc.include <"cstdint">
  return
}

// -----

/// Tests leaving modules with no includes unchanged

// CHECK-NOT:   emitc.include
// CHECK-LABEL: emitc.func @no_includes() {
// CHECK-NOT:     emitc.include
// CHECK-NEXT:    return

emitc.func @no_includes() {
  return
}

// -----

/// Tests removing includes from nested modules

// CHECK-LABEL: module @outer {
// CHECK-NOT:     emitc.include
// CHECK-NEXT:    module @inner {
// CHECK-NOT:       emitc.include
// CHECK-NEXT:      module @deep {
// CHECK-NOT:       emitc.include
// CHECK-NEXT:        emitc.func @foo() {
// CHECK-NOT:           emitc.include
// CHECK-NEXT:          return

module @outer {
  emitc.include "outer.h"
  module @inner {
    emitc.include "inner.h"
    module @deep {
      emitc.include <"deep.h">
      emitc.func @foo() {
        emitc.include <"foo.h">
        return
      }
    }
  }
}
