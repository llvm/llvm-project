// RUN: mlir-opt -finalize-memref-to-llvm  %s | FileCheck %s

// CHECK-LABEL: @empty
func.func @empty() {
  // CHECK: llvm.intr.stacksave
  // CHECK: llvm.br
  memref.alloca_scope {
    memref.alloca_scope.return
  }
  // CHECK: llvm.intr.stackrestore
  // CHECK: llvm.br
  return
}

// CHECK-LABEL: @returns_nothing
func.func @returns_nothing(%b: f32) {
  %a = arith.constant 10.0 : f32
  // CHECK: llvm.intr.stacksave
  memref.alloca_scope {
    %c = arith.addf %a, %b : f32
    memref.alloca_scope.return
  }
  // CHECK: llvm.intr.stackrestore
  return
}

// CHECK-LABEL: @returns_one_value
func.func @returns_one_value(%b: f32) -> f32 {
  %a = arith.constant 10.0 : f32
  // CHECK: llvm.intr.stacksave
  %result = memref.alloca_scope -> f32 {
    %c = arith.addf %a, %b : f32
    memref.alloca_scope.return %c: f32
  }
  // CHECK: llvm.intr.stackrestore
  return %result : f32
}

// CHECK-LABEL: @returns_multiple_values
func.func @returns_multiple_values(%b: f32) -> f32 {
  %a = arith.constant 10.0 : f32
  // CHECK: llvm.intr.stacksave
  %result1, %result2 = memref.alloca_scope -> (f32, f32) {
    %c = arith.addf %a, %b : f32
    %d = arith.subf %a, %b : f32
    memref.alloca_scope.return %c, %d: f32, f32
  }
  // CHECK: llvm.intr.stackrestore
  %result = arith.addf %result1, %result2 : f32
  return %result : f32
}

// CHECK-LABEL: @returns_index
func.func @returns_index(%n: index) -> index {
  %result = memref.alloca_scope -> index {
    memref.alloca_scope.return %n : index
  }
  // CHECK: llvm.intr.stackrestore
  // CHECK: llvm.br ^[[CONT:bb[0-9]+]](%{{.*}} : i64)
  // CHECK: ^[[CONT]](%{{.*}}: i64):
  return %result : index
}

// CHECK-LABEL: @returns_mixed_types
func.func @returns_mixed_types(%n: index, %x: f32) -> (index, f32) {
  %r1, %r2 = memref.alloca_scope -> (index, f32) {
    memref.alloca_scope.return %n, %x : index, f32
  }
  // CHECK: llvm.intr.stackrestore
  // CHECK: llvm.br ^[[DEST:bb[0-9]+]](%{{.*}}, %{{.*}} : i64, f32)
  // CHECK: ^[[DEST]](%{{.*}}: i64, %{{.*}}: f32):
  return %r1, %r2 : index, f32
}

// CHECK-LABEL: @returns_computed_index
func.func @returns_computed_index(%n: index) -> index {
  %result = memref.alloca_scope -> index {
    %c1 = arith.constant 1 : index
    %value = arith.addi %n, %c1 : index
    memref.alloca_scope.return %value : index
  }
  // CHECK: llvm.intr.stackrestore
  // CHECK: llvm.br ^[[CONT:bb[0-9]+]](%{{.*}} : i64)
  // CHECK: ^[[CONT]](%{{.*}}: i64):
  return %result : index
}
