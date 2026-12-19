// RUN: mlir-opt -convert-memref-to-emitc %s -o %t
// RUN: mlir-translate -mlir-to-cpp -file-id=model %t | FileCheck %s --check-prefix=MODEL --implicit-check-not='#include'
// RUN: mlir-translate -mlir-to-cpp -file-id=sibling %t | FileCheck %s --check-prefix=SIBLING --implicit-check-not='#include'

emitc.file "model" {
  emitc.func @allocate() {
    %buffer = memref.alloc() : memref<4xf32>
    memref.dealloc %buffer : memref<4xf32>
    emitc.return
  }
}

emitc.file "sibling" {
  emitc.func @plain() {
    emitc.return
  }
}

// MODEL: #include <stdlib.h>
// MODEL: void allocate(
// MODEL: malloc(
// MODEL: free(
// SIBLING: void plain(
