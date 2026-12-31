// RUN: mlir-opt -convert-to-emitc %s | mlir-translate -mlir-to-cpp -file-id=c | FileCheck %s --check-prefix=C --implicit-check-not='#include'
// RUN: mlir-opt -convert-math-to-emitc %s | mlir-translate -mlir-to-cpp -file-id=cpp | FileCheck %s --check-prefix=CPP --implicit-check-not='#include'

emitc.file "cpp" {
  emitc.func @sine(%x: f32) -> f32 {
    %y = math.sin %x : f32
    emitc.return %y : f32
  }
}

emitc.file "c" {
  emitc.func @plain() {
    emitc.return
  }
}

// C: void plain(
// CPP: #include <cmath>
// CPP: std::sin(
