// RUN: mlir-opt %s -cse | FileCheck %s

// CHECK-LABEL: @swapped_and
// CHECK-SAME: %[[A:.*]]: i32, %[[B:.*]]: i32
// CHECK-NEXT: %[[AND:.*]] = llvm.and %[[A]], %[[B]] : i32
// CHECK-NEXT: llvm.add %[[AND]], %[[AND]] : i32
llvm.func @swapped_and(%a: i32, %b: i32) -> i32 {
  %0 = llvm.and %a, %b : i32
  %1 = llvm.and %b, %a : i32
  %2 = llvm.add %0, %1 : i32
  llvm.return %2 : i32
}

// CHECK-LABEL: @swapped_or
// CHECK-SAME: %[[A:.*]]: i32, %[[B:.*]]: i32
// CHECK-NEXT: %[[OR:.*]] = llvm.or %[[A]], %[[B]] : i32
// CHECK-NEXT: llvm.add %[[OR]], %[[OR]] : i32
llvm.func @swapped_or(%a: i32, %b: i32) -> i32 {
  %0 = llvm.or %a, %b : i32
  %1 = llvm.or %b, %a : i32
  %2 = llvm.add %0, %1 : i32
  llvm.return %2 : i32
}

// CHECK-LABEL: @swapped_xor
// CHECK-SAME: %[[A:.*]]: i32, %[[B:.*]]: i32
// CHECK-NEXT: %[[XOR:.*]] = llvm.xor %[[A]], %[[B]] : i32
// CHECK-NEXT: llvm.add %[[XOR]], %[[XOR]] : i32
llvm.func @swapped_xor(%a: i32, %b: i32) -> i32 {
  %0 = llvm.xor %a, %b : i32
  %1 = llvm.xor %b, %a : i32
  %2 = llvm.add %0, %1 : i32
  llvm.return %2 : i32
}

// CHECK-LABEL: @swapped_fadd
// CHECK-SAME: %[[A:.*]]: f32, %[[B:.*]]: f32
// CHECK-NEXT: %[[ADD:.*]] = llvm.fadd %[[A]], %[[B]] : f32
// CHECK-NEXT: llvm.fadd %[[ADD]], %[[ADD]] : f32
llvm.func @swapped_fadd(%a: f32, %b: f32) -> f32 {
  %0 = llvm.fadd %a, %b : f32
  %1 = llvm.fadd %b, %a : f32
  %2 = llvm.fadd %0, %1 : f32
  llvm.return %2 : f32
}

// CHECK-LABEL: @swapped_fmul
// CHECK-SAME: %[[A:.*]]: f32, %[[B:.*]]: f32
// CHECK-NEXT: %[[MUL:.*]] = llvm.fmul %[[A]], %[[B]] : f32
// CHECK-NEXT: llvm.fadd %[[MUL]], %[[MUL]] : f32
llvm.func @swapped_fmul(%a: f32, %b: f32) -> f32 {
  %0 = llvm.fmul %a, %b : f32
  %1 = llvm.fmul %b, %a : f32
  %2 = llvm.fadd %0, %1 : f32
  llvm.return %2 : f32
}
