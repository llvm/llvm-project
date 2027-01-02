// RUN: mlir-opt --convert-spirv-to-llvm --split-input-file --verify-diagnostics %s | FileCheck %s
// RUN: mlir-opt --convert-spirv-to-llvm='allow-pattern-rollback=0' --split-input-file --verify-diagnostics %s | FileCheck %s

//===----------------------------------------------------------------------===//
// spirv.Branch
//===----------------------------------------------------------------------===//

spirv.module Logical GLSL450 {
  spirv.func @branch_without_arguments() -> () "None" {
	  // CHECK: llvm.br ^bb1
    spirv.Branch ^label
  // CHECK: ^bb1
  ^label:
    spirv.Return
  }

  spirv.func @branch_with_arguments() -> () "None" {
    %0 = spirv.Constant 0 : i32
    %1 = spirv.Constant true
    // CHECK: llvm.br ^bb1(%{{.*}}, %{{.*}} : i32, i1)
    spirv.Branch ^label(%0, %1: i32, i1)
  // CHECK: ^bb1(%{{.*}}: i32, %{{.*}}: i1)
  ^label(%arg0: i32, %arg1: i1):
    spirv.Return
  }
}

// -----

//===----------------------------------------------------------------------===//
// spirv.BranchConditional
//===----------------------------------------------------------------------===//

spirv.module Logical GLSL450 {
  spirv.func @cond_branch_without_arguments() -> () "None" {
    // CHECK: %[[COND:.*]] = llvm.mlir.constant(true) : i1
    %cond = spirv.Constant true
    // CHECK: lvm.cond_br %[[COND]], ^bb1, ^bb2
    spirv.BranchConditional %cond, ^true, ^false
    // CHECK: ^bb1:
  ^true:
    spirv.Return
    // CHECK: ^bb2:
  ^false:
    spirv.Return
  }

  spirv.func @cond_branch_with_arguments_nested() -> () "None" {
    // CHECK: %[[COND1:.*]] = llvm.mlir.constant(true) : i1
    %cond = spirv.Constant true
    %0 = spirv.Constant 0 : i32
    // CHECK: %[[COND2:.*]] = llvm.mlir.constant(false) : i1
    %false = spirv.Constant false
    // CHECK: llvm.cond_br %[[COND1]], ^bb1(%{{.*}}, %[[COND2]] : i32, i1), ^bb2
    spirv.BranchConditional %cond, ^outer_true(%0, %false: i32, i1), ^outer_false
  // CHECK: ^bb1(%{{.*}}: i32, %[[COND:.*]]: i1):
  ^outer_true(%arg0: i32, %arg1: i1):
    // CHECK: llvm.cond_br %[[COND]], ^bb3, ^bb4(%{{.*}}, %{{.*}} : i32, i32)
    spirv.BranchConditional %arg1, ^inner_true, ^inner_false(%arg0, %arg0: i32, i32)
  // CHECK: ^bb2:
  ^outer_false:
    spirv.Return
  // CHECK: ^bb3:
  ^inner_true:
    spirv.Return
  // CHECK: ^bb4(%{{.*}}: i32, %{{.*}}: i32):
  ^inner_false(%arg3: i32, %arg4: i32):
    spirv.Return
  }

  // CHECK-LABEL: @cond_branch_with_converted_arguments
  spirv.func @cond_branch_with_converted_arguments(%cond: i1, %ptr: !spirv.ptr<i32, Function>) -> () "None" {
    // CHECK: llvm.cond_br %{{.*}}, ^bb1(%{{.*}} : !llvm.ptr), ^bb2(%{{.*}} : !llvm.ptr)
    spirv.BranchConditional %cond, ^true(%ptr : !spirv.ptr<i32, Function>), ^false(%ptr : !spirv.ptr<i32, Function>)
  // CHECK: ^bb1(%{{.*}}: !llvm.ptr):
  ^true(%arg0: !spirv.ptr<i32, Function>):
    spirv.Return
  // CHECK: ^bb2(%{{.*}}: !llvm.ptr):
  ^false(%arg1: !spirv.ptr<i32, Function>):
    spirv.Return
  }

  spirv.func @cond_branch_with_weights(%cond: i1) -> () "None" {
    // CHECK: llvm.cond_br %{{.*}} weights([1, 2]), ^bb1, ^bb2
    spirv.BranchConditional %cond [1, 2], ^true, ^false
  // CHECK: ^bb1:
  ^true:
    spirv.Return
  // CHECK: ^bb2:
  ^false:
    spirv.Return
  }
}

// -----

//===----------------------------------------------------------------------===//
// spirv.Switch
//===----------------------------------------------------------------------===//

spirv.module Logical GLSL450 {
  // CHECK-LABEL: @switch_default_only
  spirv.func @switch_default_only(%selector: i32) "None" {
    // CHECK: llvm.switch %{{.*}} : i32, ^bb1 [
    // CHECK-NEXT: ]
    spirv.Switch %selector : i32, [
      default: ^default
    ]
  ^default:
    spirv.Return
  }

  // CHECK-LABEL: @switch_signed_with_arguments
  spirv.func @switch_signed_with_arguments(%selector: si32, %arg: i32) "None" {
    // CHECK: llvm.switch %{{.*}} : i32, ^bb1(%{{.*}} : i32) [
    // CHECK-NEXT: 0: ^bb2,
    // CHECK-NEXT: -1: ^bb3(%{{.*}}, %{{.*}} : i32, i32)
    // CHECK-NEXT: ]
    spirv.Switch %selector : si32, [
      default: ^default(%arg : i32),
      0: ^case0,
      -1: ^case1(%arg, %arg : i32, i32)
    ]
  ^default(%d: i32):
    spirv.Return
  ^case0:
    spirv.Return
  ^case1(%a: i32, %b: i32):
    spirv.Return
  }
}

// -----

// The verifier accepts targets without literals, but llvm.switch needs a case
// value per target.
spirv.module Logical GLSL450 {
  spirv.func @switch_targets_no_literals(%selector: i32) "None" {
    // expected-error@+1 {{failed to legalize operation 'spirv.Switch' that was explicitly marked illegal}}
    "spirv.Switch"(%selector)[^default, ^target]
      {case_operand_segments = array<i32: 0>,
       operandSegmentSizes = array<i32: 1, 0, 0>} : (i32) -> ()
  ^default:
    spirv.Return
  ^target:
    spirv.Return
  }
}

// -----

//===----------------------------------------------------------------------===//
// spirv.mlir.loop
//===----------------------------------------------------------------------===//

spirv.module Logical GLSL450 {
  // CHECK-LABEL: @empty_loop
  spirv.func @empty_loop() "None" {
    // CHECK: llvm.return
    spirv.mlir.loop {
    }
    spirv.Return
  }

  // CHECK-LABEL: @infinite_loop
  spirv.func @infinite_loop(%count : i32) -> () "None" {
    // CHECK:   llvm.br ^[[BB1:.*]]
    // CHECK: ^[[BB1]]:
    // CHECK:   %[[COND:.*]] = llvm.mlir.constant(true) : i1
    // CHECK:   llvm.cond_br %[[COND]], ^[[BB2:.*]], ^[[BB4:.*]]
    // CHECK: ^[[BB2]]:
    // CHECK:   llvm.br ^[[BB3:.*]]
    // CHECK: ^[[BB3]]:
    // CHECK:   llvm.br ^[[BB1]]
    // CHECK: ^[[BB4]]:
    // CHECK:   llvm.br ^[[BB5:.*]]
    // CHECK: ^[[BB5]]:
    // CHECK:   llvm.return
    spirv.mlir.loop {
      spirv.Branch ^header
    ^header:
      %cond = spirv.Constant true
      spirv.BranchConditional %cond, ^body, ^merge
    ^body:
      // Do nothing
      spirv.Branch ^continue
    ^continue:
      // Do nothing
      spirv.Branch ^header
    ^merge:
      spirv.mlir.merge
    }
    spirv.Return
  }

  // CHECK-LABEL: @loop_with_yielding_value
  spirv.func @loop_with_yielding_value(%init : i32) -> i32 "None" {
    // CHECK:   llvm.br ^[[HEADER:.*]](%{{.*}} : i32)
    // CHECK: ^[[HEADER]](%[[I:.*]]: i32):
    // CHECK:   llvm.cond_br %{{.*}}, ^[[BODY:.*]], ^[[MERGE:.*]](%[[I]] : i32)
    // CHECK: ^[[MERGE]](%[[V:.*]]: i32):
    // CHECK:   llvm.br ^[[END:.*]](%[[V]] : i32)
    // CHECK: ^[[END]](%[[RES:.*]]: i32):
    // CHECK:   llvm.return %[[RES]] : i32
    %0 = spirv.mlir.loop -> i32 {
      spirv.Branch ^header(%init : i32)
    ^header(%i : i32):
      %cond = spirv.Constant true
      spirv.BranchConditional %cond, ^body, ^merge(%i : i32)
    ^body:
      spirv.Branch ^continue
    ^continue:
      spirv.Branch ^header(%i : i32)
    ^merge(%v : i32):
      spirv.mlir.merge %v : i32
    }
    spirv.ReturnValue %0 : i32
  }
}

// -----

//===----------------------------------------------------------------------===//
// spirv.mlir.selection
//===----------------------------------------------------------------------===//

spirv.module Logical GLSL450 {
  spirv.func @selection_empty() -> () "None" {
    // CHECK: llvm.return
    spirv.mlir.selection {
    }
    spirv.Return
  }

  // CHECK-LABEL: @selection_with_merge_block_only
  spirv.func @selection_with_merge_block_only(%ptr: !spirv.ptr<i32, Function>, %val: i32) -> () "None" {
    %cond = spirv.Constant true
    // CHECK: llvm.store
    // CHECK: llvm.cond_br %{{.*}}, ^bb1, ^bb1
    // CHECK: ^bb1:
    // CHECK-NEXT: llvm.br ^bb2
    // CHECK: ^bb2:
    // CHECK-NEXT: llvm.return
    spirv.mlir.selection {
      spirv.Store "Function" %ptr, %val : i32
      spirv.BranchConditional %cond, ^merge, ^merge
    ^merge:
      spirv.mlir.merge
    }
    spirv.Return
  }

  spirv.func @selection_with_true_block_only() -> () "None" {
    // CHECK: %[[COND:.*]] = llvm.mlir.constant(true) : i1
    %cond = spirv.Constant true
    // CHECK: llvm.cond_br %[[COND]], ^bb1, ^bb2
    spirv.mlir.selection {
      spirv.BranchConditional %cond, ^true, ^merge
    // CHECK: ^bb1:
    ^true:
    // CHECK: llvm.br ^bb2
      spirv.Branch ^merge
    // CHECK: ^bb2:
    ^merge:
      // CHECK: llvm.br ^bb3
      spirv.mlir.merge
    }
    // CHECK: ^bb3:
    // CHECK-NEXT: llvm.return
    spirv.Return
  }

  // CHECK-LABEL: @selection_with_header_ops
  spirv.func @selection_with_header_ops(%cond: i1, %ptr: !spirv.ptr<i32, Function>, %val: i32) -> () "None" {
    // CHECK: llvm.store
    // CHECK: llvm.cond_br %{{.*}}, ^bb1, ^bb2
    spirv.mlir.selection {
      spirv.Store "Function" %ptr, %val : i32
      spirv.BranchConditional %cond, ^true, ^merge
    ^true:
      spirv.Branch ^merge
    ^merge:
      spirv.mlir.merge
    }
    spirv.Return
  }

  spirv.func @selection_with_both_true_and_false_block() -> () "None" {
    // CHECK: %[[COND:.*]] = llvm.mlir.constant(true) : i1
    %cond = spirv.Constant true
    // CHECK: llvm.cond_br %[[COND]], ^bb1, ^bb2
    spirv.mlir.selection {
      spirv.BranchConditional %cond, ^true, ^false
    // CHECK: ^bb1:
    ^true:
    // CHECK: llvm.br ^bb3
      spirv.Branch ^merge
    // CHECK: ^bb2:
    ^false:
    // CHECK: llvm.br ^bb3
      spirv.Branch ^merge
    // CHECK: ^bb3:
    ^merge:
      // CHECK: llvm.br ^bb4
      spirv.mlir.merge
    }
    // CHECK: ^bb4:
    // CHECK-NEXT: llvm.return
    spirv.Return
  }

  spirv.func @selection_with_early_return(%arg0: i1) -> i32 "None" {
    // CHECK: %[[ZERO:.*]] = llvm.mlir.constant(0 : i32) : i32
    %0 = spirv.Constant 0 : i32
    // CHECK: llvm.cond_br %{{.*}}, ^bb1(%[[ZERO]] : i32), ^bb2
    spirv.mlir.selection {
      spirv.BranchConditional %arg0, ^true(%0 : i32), ^merge
    // CHECK: ^bb1(%[[ARG:.*]]: i32):
    ^true(%arg1: i32):
      // CHECK: llvm.return %[[ARG]] : i32
      spirv.ReturnValue %arg1 : i32
    // CHECK: ^bb2:
    ^merge:
      // CHECK: llvm.br ^bb3
      spirv.mlir.merge
    }
    // CHECK: ^bb3:
    %one = spirv.Constant 1 : i32
    spirv.ReturnValue %one : i32
  }

  spirv.func @selection_with_yielding_value(%cond: i1) -> i32 "None" {
    // CHECK: llvm.cond_br %{{.*}}, ^bb1, ^bb2
    %0 = spirv.mlir.selection -> i32 {
      spirv.BranchConditional %cond, ^true, ^false
    // CHECK: ^bb1:
    ^true:
      // CHECK: %[[C1:.*]] = llvm.mlir.constant(1 : i32) : i32
      %cst1 = spirv.Constant 1 : i32
      // CHECK: llvm.br ^bb3(%[[C1]] : i32)
      spirv.Branch ^merge(%cst1 : i32)
    // CHECK: ^bb2:
    ^false:
      // CHECK: %[[C2:.*]] = llvm.mlir.constant(2 : i32) : i32
      %cst2 = spirv.Constant 2 : i32
      // CHECK: llvm.br ^bb3(%[[C2]] : i32)
      spirv.Branch ^merge(%cst2 : i32)
    // CHECK: ^bb3(%[[ARG:.*]]: i32):
    ^merge(%1: i32):
      // CHECK: llvm.br ^bb4(%[[ARG]] : i32)
      spirv.mlir.merge %1 : i32
    }
    // CHECK: ^bb4(%[[RES:.*]]: i32):
    // CHECK: llvm.return %[[RES]] : i32
    spirv.ReturnValue %0 : i32
  }

  spirv.func @selection_with_multiple_yielding_values(%cond: i1) -> i32 "None" {
    // CHECK: llvm.cond_br %{{.*}}, ^bb1, ^bb2
    %0:2 = spirv.mlir.selection -> i32, i32 {
      spirv.BranchConditional %cond, ^true, ^false
    // CHECK: ^bb1:
    ^true:
      // CHECK: %[[C1:.*]] = llvm.mlir.constant(1 : i32) : i32
      %cst1 = spirv.Constant 1 : i32
      // CHECK: %[[C3:.*]] = llvm.mlir.constant(3 : i32) : i32
      %cst3 = spirv.Constant 3 : i32
      // CHECK: llvm.br ^bb3(%[[C1]], %[[C3]] : i32, i32)
      spirv.Branch ^merge(%cst1, %cst3 : i32, i32)
    // CHECK: ^bb2:
    ^false:
      // CHECK: %[[C2:.*]] = llvm.mlir.constant(2 : i32) : i32
      %cst2 = spirv.Constant 2 : i32
      // CHECK: %[[C4:.*]] = llvm.mlir.constant(4 : i32) : i32
      %cst4 = spirv.Constant 4 : i32
      // CHECK: llvm.br ^bb3(%[[C2]], %[[C4]] : i32, i32)
      spirv.Branch ^merge(%cst2, %cst4 : i32, i32)
    // CHECK: ^bb3(%[[ARG:.*]]: i32, %[[ARG1:.*]]: i32):
    ^merge(%1: i32, %2: i32):
      // CHECK: llvm.br ^bb4(%[[ARG]], %[[ARG1]] : i32, i32)
      spirv.mlir.merge %1, %2 : i32, i32
    }
    // CHECK: ^bb4(%[[ARG2:.*]]: i32, %[[ARG3:.*]]: i32):
    // Makes sure both values are used.
    // CHECK: %[[RES:.*]] = llvm.add %[[ARG2]], %[[ARG3]] : i32
    %sum = spirv.IAdd %0#0, %0#1 : i32
    // CHECK: llvm.return %[[RES]] : i32
    spirv.ReturnValue %sum : i32
  }
}

// -----

//===----------------------------------------------------------------------===//
// spirv.Unreachable
//===----------------------------------------------------------------------===//

spirv.module Logical GLSL450 {
  // CHECK-LABEL: @unreachable
  spirv.func @unreachable() -> () "None" {
    // CHECK: llvm.br ^bb1
    spirv.Branch ^label
  // CHECK: ^bb1:
  ^label:
    // CHECK: llvm.unreachable
    spirv.Unreachable
  }
}

// -----

//===----------------------------------------------------------------------===//
// spirv.KHR.Abort
//===----------------------------------------------------------------------===//

spirv.module Logical GLSL450 {
  // CHECK-DAG: llvm.func spir_funccc @_Z16__spirv_AbortKHRj(i32) attributes {no_unwind, noreturn}
  // CHECK-DAG: llvm.func spir_funccc @_Z16__spirv_AbortKHRf(f32) attributes {no_unwind, noreturn}

  // CHECK-LABEL: @abort_i32
  // CHECK-SAME: (%[[MSG:.*]]: i32)
  spirv.func @abort_i32(%msg: i32) -> () "None" {
    // CHECK: llvm.call spir_funccc @_Z16__spirv_AbortKHRj(%[[MSG]]) {no_unwind, noreturn} : (i32) -> ()
    // CHECK-NEXT: llvm.unreachable
    spirv.KHR.Abort %msg : i32
  }

  // CHECK-LABEL: @abort_f32
  // CHECK-SAME: (%[[MSG:.*]]: f32)
  spirv.func @abort_f32(%msg: f32) -> () "None" {
    // CHECK: llvm.call spir_funccc @_Z16__spirv_AbortKHRf(%[[MSG]]) {no_unwind, noreturn} : (f32) -> ()
    // CHECK-NEXT: llvm.unreachable
    spirv.KHR.Abort %msg : f32
  }
}

// -----

spirv.module Logical GLSL450 {
  spirv.func @abort_vector(%msg: vector<2xi32>) -> () "None" {
    // expected-error@+1 {{failed to legalize operation 'spirv.KHR.Abort' that was explicitly marked illegal}}
    spirv.KHR.Abort %msg : vector<2xi32>
  }
}

// -----

spirv.module Logical GLSL450 {
  spirv.func @_Z16__spirv_AbortKHRj(%x: f32) -> () "None" {
    spirv.Return
  }
  spirv.func @abort_signature_mismatch(%msg: i32) -> () "None" {
    // expected-error@+1 {{failed to legalize operation 'spirv.KHR.Abort' that was explicitly marked illegal}}
    spirv.KHR.Abort %msg : i32
  }
}

// -----

//===----------------------------------------------------------------------===//
// spirv.LifetimeStart / spirv.LifetimeStop
//===----------------------------------------------------------------------===//

spirv.module Physical64 OpenCL {
  // CHECK-LABEL: @lifetime
  spirv.func @lifetime() "None" {
    // CHECK: %[[ALLOCA:.*]] = llvm.alloca %{{.*}} x f32 : (i32) -> !llvm.ptr
    %0 = spirv.Variable : !spirv.ptr<f32, Function>
    // CHECK: llvm.intr.lifetime.start %[[ALLOCA]] : !llvm.ptr
    spirv.LifetimeStart %0, 0 : !spirv.ptr<f32, Function>
    %1 = spirv.Bitcast %0 : !spirv.ptr<f32, Function> to !spirv.ptr<i8, Function>
    // CHECK: llvm.intr.lifetime.end %[[ALLOCA]] : !llvm.ptr
    spirv.LifetimeStop %1, 4 : !spirv.ptr<i8, Function>
    spirv.Return
  }

  // CHECK-LABEL: @lifetime_struct
  spirv.func @lifetime_struct() "None" {
    // CHECK: %[[ALLOCA:.*]] = llvm.alloca
    %0 = spirv.Variable : !spirv.ptr<!spirv.struct<(i32, i64)>, Function>
    %1 = spirv.Bitcast %0 : !spirv.ptr<!spirv.struct<(i32, i64)>, Function> to !spirv.ptr<i8, Function>
    // CHECK: llvm.intr.lifetime.start %[[ALLOCA]] : !llvm.ptr
    spirv.LifetimeStart %1, 16 : !spirv.ptr<i8, Function>
    // CHECK: llvm.intr.lifetime.end %[[ALLOCA]] : !llvm.ptr
    spirv.LifetimeStop %1, 16 : !spirv.ptr<i8, Function>
    spirv.Return
  }

  // CHECK-LABEL: @lifetime_not_alloca
  spirv.func @lifetime_not_alloca(%arg0: !spirv.ptr<f32, Function>) "None" {
    // CHECK-NOT: llvm.intr.lifetime
    spirv.LifetimeStart %arg0, 0 : !spirv.ptr<f32, Function>
    spirv.LifetimeStop %arg0, 0 : !spirv.ptr<f32, Function>
    // CHECK: llvm.return
    spirv.Return
  }

  // CHECK-LABEL: @lifetime_partial
  spirv.func @lifetime_partial() "None" {
    // CHECK-NOT: llvm.intr.lifetime
    %0 = spirv.Variable : !spirv.ptr<!spirv.array<4 x f32>, Function>
    spirv.LifetimeStart %0, 4 : !spirv.ptr<!spirv.array<4 x f32>, Function>
    spirv.LifetimeStop %0, 4 : !spirv.ptr<!spirv.array<4 x f32>, Function>
    // CHECK: llvm.return
    spirv.Return
  }
}
