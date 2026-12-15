// RUN: mlir-opt %s -mlgo-add-reflection-map="included-field-attrs=first" | \
// RUN:   mlir-opt -mlgo-add-reflection-map="included-field-attrs=second" | FileCheck %s

// Each pass generates a reflection map and requests both headers.
module @headers {
  emitc.verbatim "#define _POSIX_C_SOURCE 200809L"
  emitc.include <"map">
  emitc.class @First {
    emitc.field @x : i32 {first = ["x"]}
  }
  emitc.class @Second {
    emitc.field @y : i32 {second = ["y"]}
  }
}

// CHECK-LABEL: module @headers {
// CHECK-NEXT:    emitc.verbatim "#define _POSIX_C_SOURCE 200809L"
// CHECK-NEXT:    emitc.include <"map">{{$}}
// CHECK-NEXT:    emitc.include <"map"> {emitc.generated}
// CHECK-NEXT:    emitc.include <"string"> {emitc.generated}
// CHECK-NEXT:    emitc.class @First
// CHECK:           emitc.field @reflectionMap
// CHECK:         emitc.class @Second
// CHECK:           emitc.field @reflectionMap
