// RUN: mlir-opt -pass-pipeline='builtin.module(func.func(convert-math-to-emitc))' %s | FileCheck %s --implicit-check-not=emitc.include
// RUN: mlir-opt -pass-pipeline='builtin.module(func.func(convert-to-emitc{filter-dialects=math}))' %s | FileCheck %s --implicit-check-not=emitc.include

func.func @sine(%x: f32) -> f32 {
  %y = math.sin %x : f32
  return %y : f32
}

// CHECK: emitc.call_opaque "std::sin"
