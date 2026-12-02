// RUN: mlir-opt --remove-emitc-includes %s | FileCheck %s

// CHECK-NOT:  emitc.include
// CHECK:      func.func @emitc_include() {
// CHECK-NOT:    emitc.include
// CHECK-NEXT:   return

emitc.include "local.h"
emitc.include <"vector">

func.func @emitc_include() {
  emitc.include <"cstdint">
  return
}
