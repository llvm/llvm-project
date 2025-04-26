// RUN: mlir-opt %s -inline | FileCheck %s --check-prefix=INLINE

func.func private @callee_with_loop(%cond: i1, %init: i32) -> i32 {
  %result = scf.loop token(%loop) iter_args(%arg = %init) : i32 -> i32 {
    scf.if %cond {
      scf.break [%loop] %arg : i32
    }
    %next = "test.next"(%arg) : (i32) -> i32
    scf.continue [%loop] %next : i32
  }
  return %result : i32
}

// INLINE-LABEL: func.func @inline_loop(
// INLINE-NOT: func.call
// INLINE: scf.loop token(%[[LOOP:[^ )]+]])
// INLINE: scf.break [%[[LOOP]]]
// INLINE: scf.continue [%[[LOOP]]]
// INLINE-NOT: func.call
// INLINE: return
func.func @inline_loop(%cond: i1, %init: i32) -> i32 {
  %result = func.call @callee_with_loop(%cond, %init) : (i1, i32) -> i32
  return %result : i32
}
