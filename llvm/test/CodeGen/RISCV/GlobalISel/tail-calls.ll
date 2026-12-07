; RUN: llc -O2 -mtriple=riscv64 -global-isel -global-isel-abort=1 -verify-machineinstrs < %s | FileCheck %s --check-prefixes=CHECK,RV64-O2
; RUN: llc -O0 -mtriple=riscv64 -global-isel -global-isel-abort=1 -verify-machineinstrs < %s | FileCheck %s --check-prefixes=CHECK
; RUN: llc -O2 -mtriple=riscv32 -global-isel -global-isel-abort=1 -verify-machineinstrs < %s | FileCheck %s --check-prefixes=CHECK,RV32-O2
; RUN: llc -O0 -mtriple=riscv32 -global-isel -global-isel-abort=1 -verify-machineinstrs < %s | FileCheck %s --check-prefixes=CHECK

declare i64 @callee_stack_i64(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64)
declare i32 @callee_reg(i32, i32)
declare void @callee_void()
declare void @external_call()
declare ghccc void @ghccc_callee()

; Regression test for #245894: musttail call with stack-passed arguments must
; be lowered as a tail call rather than silently lowered as a normal call.
define i64 @musttail_stack_args(i64 %p0, i64 %p1, i64 %p2, i64 %p3, i64 %p4, i64 %p5, i64 %p6, i64 %p7, i64 %p8, i64 %p9) nounwind {
; CHECK-LABEL: musttail_stack_args:
; RV64-O2:       sd zero, 0(sp)
; RV32-O2-DAG:   sw zero, 48(sp)
; RV32-O2-DAG:   sw zero, 52(sp)
; CHECK-NOT:     call callee_stack_i64
; CHECK:         tail callee_stack_i64
; CHECK-NOT:     ret
entry:
  %r = musttail call i64 @callee_stack_i64(i64 %p0, i64 %p1, i64 %p2, i64 %p3, i64 %p4, i64 %p5, i64 %p6, i64 %p7, i64 0, i64 %p9)
  ret i64 %r
}

; A musttail call swapping stack-passed arguments must load both incoming slots
; before overwriting either slot.
define i64 @musttail_stack_args_swap(i64 %p0, i64 %p1, i64 %p2, i64 %p3, i64 %p4, i64 %p5, i64 %p6, i64 %p7, i64 %p8, i64 %p9) nounwind {
; CHECK-LABEL: musttail_stack_args_swap:
; RV64-O2:       ld [[R8:[a-z0-9]+]], 0(sp)
; RV64-O2:       ld [[R9:[a-z0-9]+]], 8(sp)
; RV64-O2:       sd [[R9]], 0(sp)
; RV64-O2:       sd [[R8]], 8(sp)
; CHECK-NOT:     call callee_stack_i64
; CHECK:         tail callee_stack_i64
; CHECK-NOT:     ret
entry:
  %r = musttail call i64 @callee_stack_i64(i64 %p0, i64 %p1, i64 %p2, i64 %p3, i64 %p4, i64 %p5, i64 %p6, i64 %p7, i64 %p9, i64 %p8)
  ret i64 %r
}

; A musttail call with stack-passed arguments when the caller has its own stack
; frame: outgoing stack arguments must be stored via the fixed incoming argument
; slots (offset by the caller's frame size) before the epilogue restores sp.
define i64 @musttail_stack_args_with_frame(i64 %p0, i64 %p1, i64 %p2, i64 %p3, i64 %p4, i64 %p5, i64 %p6, i64 %p7, i64 %p8, i64 %p9) nounwind {
; CHECK-LABEL: musttail_stack_args_with_frame:
; RV64-O2:       addi sp, sp, -[[FRAME:[0-9]+]]
; RV32-O2:       addi sp, sp, -[[FRAME:[0-9]+]]
; CHECK:         call external_call
; RV64-O2:       sd zero, [[FRAME]](sp)
; RV64-O2:       addi sp, sp, [[FRAME]]
; RV32-O2:       sw zero, {{[1-9][0-9]*}}(sp)
; RV32-O2:       addi sp, sp, [[FRAME]]
; CHECK-NOT:     call callee_stack_i64
; CHECK:         tail callee_stack_i64
; CHECK-NOT:     ret
entry:
  call void @external_call()
  %r = musttail call i64 @callee_stack_i64(i64 %p0, i64 %p1, i64 %p2, i64 %p3, i64 %p4, i64 %p5, i64 %p6, i64 %p7, i64 0, i64 %p9)
  ret i64 %r
}

; Direct tail call with register-only arguments.
define i32 @tail_call_direct(i32 %a, i32 %b) nounwind {
; CHECK-LABEL: tail_call_direct:
; CHECK-NOT:     call callee_reg
; CHECK:         tail callee_reg
; CHECK-NOT:     ret
entry:
  %r = tail call i32 @callee_reg(i32 %b, i32 %a)
  ret i32 %r
}

; Indirect tail call via function pointer argument.
define i32 @tail_call_indirect(ptr %fn, i32 %a, i32 %b) nounwind {
; CHECK-LABEL: tail_call_indirect:
; CHECK-NOT:     jalr
; CHECK:         jr
; CHECK-NOT:     ret
entry:
  %r = tail call i32 %fn(i32 %a, i32 %b)
  ret i32 %r
}

; Indirect tail call where the callee pointer comes from a generic load.
define i32 @tail_call_indirect_load(ptr %p, i32 %a, i32 %b) nounwind {
; CHECK-LABEL: tail_call_indirect_load:
; CHECK-NOT:     jalr
; CHECK:         jr
; CHECK-NOT:     ret
entry:
  %fn = load ptr, ptr %p
  %r = tail call i32 %fn(i32 %a, i32 %b)
  ret i32 %r
}

; Non-musttail call with stack-passed arguments is not tail-called.
define i64 @non_musttail_stack_args(i64 %p0, i64 %p1, i64 %p2, i64 %p3, i64 %p4, i64 %p5, i64 %p6, i64 %p7, i64 %p8, i64 %p9) nounwind {
; CHECK-LABEL: non_musttail_stack_args:
; CHECK:         call callee_stack_i64
; CHECK:         ret
entry:
  %r = tail call i64 @callee_stack_i64(i64 %p0, i64 %p1, i64 %p2, i64 %p3, i64 %p4, i64 %p5, i64 %p6, i64 %p7, i64 0, i64 %p9)
  ret i64 %r
}

; Interrupt handlers must not emit tail calls.
define void @interrupt_no_tail_call() "interrupt"="machine" nounwind {
; CHECK-LABEL: interrupt_no_tail_call:
; CHECK-NOT:     tail callee_void
; CHECK:         call callee_void
entry:
  tail call void @callee_void()
  ret void
}

; A ccc caller must not tail-call a ghccc callee (ghccc preserves no CSRs).
define void @ccc_to_ghccc_no_tail_call() nounwind {
; CHECK-LABEL: ccc_to_ghccc_no_tail_call:
; CHECK:         call ghccc_callee
; CHECK:         ret
entry:
  tail call ghccc void @ghccc_callee()
  ret void
}

; A variadic caller can tail-call a register-only callee after restoring its
; varargs save area in the epilogue.
define void @vararg_caller_tail_call(i32 %a, ...) nounwind {
; CHECK-LABEL: vararg_caller_tail_call:
; CHECK-NOT:     call callee_void
; CHECK:         tail callee_void
; CHECK-NOT:     ret
entry:
  tail call void @callee_void()
  ret void
}
