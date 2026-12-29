// RUN: mlir-opt %s -acc-specialize-for-device=the-device-types=3,4 -allow-unregistered-dialect | FileCheck %s
// RUN: mlir-opt %s -acc-specialize-for-device=the-device-types=4 -allow-unregistered-dialect | FileCheck %s --check-prefix=SINGLE

//===----------------------------------------------------------------------===//
// Data entry ops in specialized routines
//===----------------------------------------------------------------------===//

acc.routine @acc_routine_0 func(@attach) seq
// CHECK-LABEL: func.func @attach
// CHECK-NOT:   acc.attach
func.func @attach(%arg0 : memref<i32>) attributes {acc.specialized_routine = #acc.specialized_routine<@acc_routine_0, <seq>, "attach">} {
  %c0 = arith.constant 0 : i32
  %0 = acc.attach varPtr(%arg0 : memref<i32>) -> memref<i32>
  memref.store %c0, %0[] : memref<i32>
  return
}

acc.routine @acc_routine_1 func(@copyin) seq
// CHECK-LABEL: func.func @copyin
// CHECK-NOT:   acc.copyin
func.func @copyin(%arg0 : memref<i32>) attributes {acc.specialized_routine = #acc.specialized_routine<@acc_routine_1, <seq>, "copyin">} {
  %c0 = arith.constant 0 : i32
  %0 = acc.copyin varPtr(%arg0 : memref<i32>) -> memref<i32>
  memref.store %c0, %0[] : memref<i32>
  return
}

acc.routine @acc_routine_2 func(@create) seq
// CHECK-LABEL: func.func @create
// CHECK-NOT:   acc.create
func.func @create(%arg0 : memref<i32>) attributes {acc.specialized_routine = #acc.specialized_routine<@acc_routine_2, <seq>, "create">} {
  %c0 = arith.constant 0 : i32
  %0 = acc.create varPtr(%arg0 : memref<i32>) -> memref<i32>
  memref.store %c0, %0[] : memref<i32>
  return
}

acc.routine @acc_routine_3 func(@present) seq
// CHECK-LABEL: func.func @present
// CHECK-NOT:   acc.present
func.func @present(%arg0 : memref<i32>) attributes {acc.specialized_routine = #acc.specialized_routine<@acc_routine_3, <seq>, "present">} {
  %c0 = arith.constant 0 : i32
  %0 = acc.present varPtr(%arg0 : memref<i32>) -> memref<i32>
  memref.store %c0, %0[] : memref<i32>
  return
}

//===----------------------------------------------------------------------===//
// Data entry ops INSIDE compute constructs (non-specialized functions)
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @copyin_inside_parallel
// CHECK:       acc.parallel
// CHECK-NOT:   acc.copyin
// CHECK:       acc.yield
func.func @copyin_inside_parallel(%arg0 : memref<i32>) {
  %c0 = arith.constant 0 : i32
  acc.parallel {
    %0 = acc.copyin varPtr(%arg0 : memref<i32>) -> memref<i32>
    memref.store %c0, %0[] : memref<i32>
    acc.yield
  }
  return
}

//===----------------------------------------------------------------------===//
// Data entry ops OUTSIDE compute constructs should NOT be removed
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @copyin_outside_parallel
// CHECK:       acc.copyin
// CHECK:       acc.parallel
func.func @copyin_outside_parallel(%arg0 : memref<i32>) {
  %c0 = arith.constant 0 : i32
  %0 = acc.copyin varPtr(%arg0 : memref<i32>) -> memref<i32>
  acc.parallel dataOperands(%0 : memref<i32>) {
    memref.store %c0, %0[] : memref<i32>
    acc.yield
  }
  return
}

//===----------------------------------------------------------------------===//
// Nested data constructs inside compute construct (non-specialized function).
// After inlining an acc routine that has its own data region into a parallel
// loop body, the inlined acc.data/acc.copyin end up inside acc.parallel.
// The outer acc.parallel must NOT be unwrapped even though the inner data
// ops are stripped. Regression test for greedy driver worklist expansion.
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @nested_data_inside_parallel
// CHECK:       acc.copyin
// CHECK:       acc.parallel
// CHECK-NOT:   acc.data
// CHECK-NOT:   acc.copyin
// CHECK:       acc.yield
func.func @nested_data_inside_parallel(%arg0 : memref<i32>, %arg1 : memref<i32>) {
  %c0 = arith.constant 0 : i32
  %0 = acc.copyin varPtr(%arg0 : memref<i32>) -> memref<i32>
  acc.parallel dataOperands(%0 : memref<i32>) {
    %1 = acc.copyin varPtr(%arg1 : memref<i32>) -> memref<i32>
    acc.data dataOperands(%1 : memref<i32>) {
      memref.store %c0, %arg1[] : memref<i32>
      acc.terminator
    }
    acc.yield
  }
  return
}

//===----------------------------------------------------------------------===//
// Data exit ops in specialized routines
//===----------------------------------------------------------------------===//

acc.routine @acc_routine_copyout func(@copyout) worker
// CHECK-LABEL: func.func @copyout
// CHECK-NOT:   acc.copyout
func.func @copyout(%arg0 : memref<i32>) attributes {acc.specialized_routine = #acc.specialized_routine<@acc_routine_copyout, <worker>, "copyout">} {
  %0 = acc.copyin varPtr(%arg0 : memref<i32>) -> memref<i32>
  acc.copyout accPtr(%0 : memref<i32>) to varPtr(%arg0 : memref<i32>)
  return
}

acc.routine @acc_routine_delete func(@delete) worker
// CHECK-LABEL: func.func @delete
// CHECK-NOT:   acc.delete
func.func @delete(%arg0 : memref<i32>) attributes {acc.specialized_routine = #acc.specialized_routine<@acc_routine_delete, <worker>, "delete">} {
  %0 = acc.create varPtr(%arg0 : memref<i32>) -> memref<i32>
  acc.delete accPtr(%0 : memref<i32>)
  return
}

//===----------------------------------------------------------------------===//
// Erase ops (unstructured data and runtime ops)
//===----------------------------------------------------------------------===//

acc.routine @acc_routine_enter_data func(@enter_data) worker
// CHECK-LABEL: func.func @enter_data
// CHECK-NOT:   acc.enter_data
func.func @enter_data(%arg0 : memref<i32>) attributes {acc.specialized_routine = #acc.specialized_routine<@acc_routine_enter_data, <worker>, "enter_data">} {
  %0 = acc.create varPtr(%arg0 : memref<i32>) -> memref<i32>
  acc.enter_data dataOperands(%0 : memref<i32>)
  return
}

acc.routine @acc_routine_init func(@init_op) worker
// CHECK-LABEL: func.func @init_op
// CHECK-NOT:   acc.init
func.func @init_op() attributes {acc.specialized_routine = #acc.specialized_routine<@acc_routine_init, <worker>, "init_op">} {
  acc.init
  return
}

acc.routine @acc_routine_wait func(@wait_op) worker
// CHECK-LABEL: func.func @wait_op
// CHECK-NOT:   acc.wait
func.func @wait_op() attributes {acc.specialized_routine = #acc.specialized_routine<@acc_routine_wait, <worker>, "wait_op">} {
  acc.wait
  return
}

//===----------------------------------------------------------------------===//
// Region unwrap (structured data and compute constructs)
//===----------------------------------------------------------------------===//

acc.routine @acc_routine_data func(@data_construct) worker
// CHECK-LABEL: func.func @data_construct
// CHECK-NOT:   acc.data
// CHECK:       arith.constant 42
func.func @data_construct(%arg0 : memref<i32>) attributes {acc.specialized_routine = #acc.specialized_routine<@acc_routine_data, <worker>, "data_construct">} {
  %d = acc.create varPtr(%arg0 : memref<i32>) -> memref<i32>
  acc.data dataOperands(%d : memref<i32>) {
    %c42 = arith.constant 42 : i32
    memref.store %c42, %arg0[] : memref<i32>
    acc.terminator
  }
  return
}

// A multi-block region cannot be inlined into the parent block, so it is
// wrapped in scf.execute_region.
func.func private @then_fn()
func.func private @else_fn()

acc.routine @acc_routine_data_multi_block func(@data_multi_block) worker
// CHECK-LABEL: func.func @data_multi_block(
// CHECK-NOT:   acc.data
// CHECK:       scf.execute_region {
// CHECK-NEXT:    cf.cond_br %{{.*}}, ^[[THEN:bb[0-9]+]], ^[[ELSE:bb[0-9]+]]
// CHECK-NEXT:  ^[[THEN]]:
// CHECK-NEXT:    call @then_fn()
// CHECK-NEXT:    scf.yield
// CHECK-NEXT:  ^[[ELSE]]:
// CHECK-NEXT:    call @else_fn()
// CHECK-NEXT:    scf.yield
// CHECK-NEXT:  }
// CHECK-NEXT:  return
func.func @data_multi_block(%arg0 : memref<i32>, %cond : i1) attributes {acc.specialized_routine = #acc.specialized_routine<@acc_routine_data_multi_block, <worker>, "data_multi_block">} {
  %d = acc.create varPtr(%arg0 : memref<i32>) -> memref<i32>
  acc.data dataOperands(%d : memref<i32>) {
    cf.cond_br %cond, ^bb1, ^bb2
  ^bb1:
    func.call @then_fn() : () -> ()
    acc.terminator
  ^bb2:
    func.call @else_fn() : () -> ()
    acc.terminator
  }
  return
}

acc.routine @acc_routine_parallel func(@parallel_construct) worker
// CHECK-LABEL: func.func @parallel_construct
// CHECK-NOT:   acc.parallel
// CHECK:       arith.constant 44
func.func @parallel_construct(%arg0 : memref<i32>) attributes {acc.specialized_routine = #acc.specialized_routine<@acc_routine_parallel, <worker>, "parallel_construct">} {
  acc.parallel {
    %c44 = arith.constant 44 : i32
    memref.store %c44, %arg0[] : memref<i32>
    acc.yield
  }
  return
}

acc.routine @acc_routine_serial func(@serial_construct) worker
// CHECK-LABEL: func.func @serial_construct
// CHECK-NOT:   acc.serial
// CHECK:       arith.constant 45
func.func @serial_construct(%arg0 : memref<i32>) attributes {acc.specialized_routine = #acc.specialized_routine<@acc_routine_serial, <worker>, "serial_construct">} {
  acc.serial {
    %c45 = arith.constant 45 : i32
    memref.store %c45, %arg0[] : memref<i32>
    acc.yield
  }
  return
}

acc.routine @acc_routine_kernels func(@kernels_construct) worker
// CHECK-LABEL: func.func @kernels_construct
// CHECK-NOT:   acc.kernels
// CHECK:       arith.constant 46
func.func @kernels_construct(%arg0 : memref<i32>) attributes {acc.specialized_routine = #acc.specialized_routine<@acc_routine_kernels, <worker>, "kernels_construct">} {
  acc.kernels {
    %c46 = arith.constant 46 : i32
    memref.store %c46, %arg0[] : memref<i32>
    acc.terminator
  }
  return
}

//===----------------------------------------------------------------------===//
// Declare enter/exit strip in device routines
//===----------------------------------------------------------------------===//

acc.routine @acc_routine_declare func(@dev_routine_declare) worker
// CHECK-LABEL: func.func @dev_routine_declare
// CHECK-NOT: acc.declare_enter
// CHECK-NOT: acc.declare_exit
func.func @dev_routine_declare() attributes {acc.specialized_routine = #acc.specialized_routine<@acc_routine_declare, <worker>, "dev_routine_declare">} {
  %var = memref.alloca() : memref<f32>
  %c = acc.create varPtr(%var : memref<f32>) -> memref<f32>
  %t = acc.declare_enter dataOperands(%c : memref<f32>)
  acc.declare_exit token(%t) dataOperands(%c : memref<f32>)
  return
}

//===----------------------------------------------------------------------===//
// acc.on_device folding
//===----------------------------------------------------------------------===//

acc.routine @acc_routine_on_device_host func(@fold_on_device_host) seq
// CHECK-LABEL: func.func @fold_on_device_host
// CHECK-NOT:   acc.on_device
// CHECK:       %[[FALSE:.*]] = arith.constant false
// CHECK:       "test.test"(%[[FALSE]]) : (i1) -> ()
func.func @fold_on_device_host() attributes {acc.specialized_routine = #acc.specialized_routine<@acc_routine_on_device_host, <seq>, "fold_on_device_host">} {
  %host = arith.constant 2 : i32
  %on_host = acc.on_device %host : i32 -> i1
  "test.test"(%on_host) : (i1) -> ()
  return
}

acc.routine @acc_routine_on_device_not_host func(@fold_on_device_not_host) seq
// CHECK-LABEL: func.func @fold_on_device_not_host
// CHECK-NOT:   acc.on_device
// CHECK:       %[[TRUE:.*]] = arith.constant true
// CHECK:       "test.test"(%[[TRUE]]) : (i1) -> ()
func.func @fold_on_device_not_host() attributes {acc.specialized_routine = #acc.specialized_routine<@acc_routine_on_device_not_host, <seq>, "fold_on_device_not_host">} {
  %not_host = arith.constant 3 : i32
  %on_not_host = acc.on_device %not_host : i32 -> i1
  "test.test"(%on_not_host) : (i1) -> ()
  return
}

// CHECK-LABEL: func.func @fold_on_device_inside_parallel
// CHECK:       acc.parallel
// CHECK-NOT:   acc.on_device
// CHECK:       %[[FALSE:.*]] = arith.constant false
// CHECK:       "test.test"(%[[FALSE]]) : (i1) -> ()
func.func @fold_on_device_inside_parallel() {
  %host = arith.constant 2 : i32
  acc.parallel {
    %on_host = acc.on_device %host : i32 -> i1
    "test.test"(%on_host) : (i1) -> ()
    acc.yield
  }
  return
}

// CHECK-LABEL: func.func @fold_on_device_inside_parallel_alt
// CHECK:       acc.parallel
// CHECK-NOT:   acc.on_device
// CHECK:       %[[TRUE:.*]] = arith.constant true
// CHECK:       "test.test"(%[[TRUE]]) : (i1) -> ()
func.func @fold_on_device_inside_parallel_alt() {
  %nvidia = arith.constant 4 : i32
  acc.parallel {
    %on_nvidia = acc.on_device %nvidia : i32 -> i1
    "test.test"(%on_nvidia) : (i1) -> ()
    acc.yield
  }
  return
}

// CHECK-LABEL: func.func @fold_on_device_dynamic_inside_parallel
// CHECK-SAME:      (%[[TYPE:.*]]: i32)
// CHECK:         acc.parallel
// CHECK:         %[[C3:.*]] = arith.constant 3 : i32
// CHECK:         %[[EQ3:.*]] = arith.cmpi eq, %[[TYPE]], %[[C3]] : i32
// CHECK:         %[[C4:.*]] = arith.constant 4 : i32
// CHECK:         %[[EQ4:.*]] = arith.cmpi eq, %[[TYPE]], %[[C4]] : i32
// CHECK:         %[[OR:.*]] = arith.ori %[[EQ3]], %[[EQ4]] : i1
// CHECK:         "test.test"(%[[OR]]) : (i1) -> ()
// A single device type needs one comparison and no disjunction.
// SINGLE-LABEL: func.func @fold_on_device_dynamic_inside_parallel
// SINGLE-SAME:      (%[[TYPE:.*]]: i32)
// SINGLE:         acc.parallel
// SINGLE:         %[[C4:.*]] = arith.constant 4 : i32
// SINGLE:         %[[EQ:.*]] = arith.cmpi eq, %[[TYPE]], %[[C4]] : i32
// SINGLE:         "test.test"(%[[EQ]]) : (i1) -> ()
func.func @fold_on_device_dynamic_inside_parallel(%type: i32) {
  acc.parallel {
    %on_device = acc.on_device %type : i32 -> i1
    "test.test"(%on_device) : (i1) -> ()
    acc.yield
  }
  return
}

// CHECK-LABEL: func.func @on_device_outside_parallel
// CHECK:       acc.on_device
// CHECK:       acc.parallel
func.func @on_device_outside_parallel() {
  %host = arith.constant 2 : i32
  %on_host = acc.on_device %host : i32 -> i1
  "test.test"(%on_host) : (i1) -> ()
  acc.parallel {
    acc.yield
  }
  return
}

//===----------------------------------------------------------------------===//
// Nested compute constructs
//===----------------------------------------------------------------------===//

// A nested construct with no privatization clause is inlined.
// CHECK-LABEL: func.func @nested_parallel_inlined
// CHECK:       acc.parallel
// CHECK-NOT:   acc.parallel
// CHECK:       arith.addi
func.func @nested_parallel_inlined(%arg0 : memref<i32>) {
  %c1 = arith.constant 1 : i32
  acc.parallel {
    acc.parallel {
      %v = memref.load %arg0[] : memref<i32>
      %add = arith.addi %v, %c1 : i32
      memref.store %add, %arg0[] : memref<i32>
      acc.yield
    }
    acc.yield
  }
  return
}

acc.firstprivate.recipe @firstprivatization_memref_i32 : memref<i32> init {
^bb0(%arg0: memref<i32>):
  %0 = memref.alloca() : memref<i32>
  acc.yield %0 : memref<i32>
} copy {
^bb0(%arg0: memref<i32>, %arg1: memref<i32>):
  %0 = memref.load %arg0[] : memref<i32>
  memref.store %0, %arg1[] : memref<i32>
  acc.terminator
}

// A nested construct with a firstprivate clause keeps that clause.
// CHECK-LABEL: func.func @nested_parallel_firstprivate
// CHECK:       acc.firstprivate
// CHECK:       acc.parallel firstprivate
// CHECK:       arith.addi
// CHECK:       acc.yield
// CHECK:       acc.yield
func.func @nested_parallel_firstprivate(%arg0 : memref<i32>) {
  %c1 = arith.constant 1 : i32
  %copy = acc.copyin varPtr(%arg0 : memref<i32>) -> memref<i32>
  acc.parallel dataOperands(%copy : memref<i32>) {
    %fp = acc.firstprivate varPtr(%copy : memref<i32>) recipe(@firstprivatization_memref_i32) -> memref<i32>
    acc.parallel firstprivate(%fp : memref<i32>) {
      %v = memref.load %fp[] : memref<i32>
      %add = arith.addi %v, %c1 : i32
      memref.store %add, %fp[] : memref<i32>
      acc.yield
    }
    acc.yield
  }
  return
}
