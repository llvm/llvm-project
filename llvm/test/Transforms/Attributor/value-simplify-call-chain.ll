; REQUIRES: asserts
; RUN: opt -passes=attributor -attributor-max-iterations=12 -debug-only=attributor -disable-output < %s 2>&1 | FileCheck %s

; Each call passes the result of the previous call to @select_i32, which returns
; one of its arguments. If each call result took all values of its call site
; operand, the sets would grow with each call in the chain and each call would
; need one more fixpoint iteration, so the iteration limit would be hit. The
; output IR does not change, so this test checks the number of iterations.

; CHECK: [Attributor] Fixpoint iteration done after: 11/12 iterations

define internal i32 @select_i32(ptr %p, i32 %a, i32 %b) {
  %v = load i8, ptr %p
  %c = icmp eq i8 %v, 0
  %sel = select i1 %c, i32 %a, i32 %b
  ret i32 %sel
}

define i32 @chain(ptr %p, ptr %in) {
  %r0 = load i32, ptr %in
  %in1 = getelementptr i32, ptr %in, i64 1
  %x1 = load i32, ptr %in1
  %r1 = call i32 @select_i32(ptr %p, i32 %r0, i32 %x1)
  %in2 = getelementptr i32, ptr %in, i64 2
  %x2 = load i32, ptr %in2
  %r2 = call i32 @select_i32(ptr %p, i32 %r1, i32 %x2)
  %in3 = getelementptr i32, ptr %in, i64 3
  %x3 = load i32, ptr %in3
  %r3 = call i32 @select_i32(ptr %p, i32 %r2, i32 %x3)
  %in4 = getelementptr i32, ptr %in, i64 4
  %x4 = load i32, ptr %in4
  %r4 = call i32 @select_i32(ptr %p, i32 %r3, i32 %x4)
  %in5 = getelementptr i32, ptr %in, i64 5
  %x5 = load i32, ptr %in5
  %r5 = call i32 @select_i32(ptr %p, i32 %r4, i32 %x5)
  %in6 = getelementptr i32, ptr %in, i64 6
  %x6 = load i32, ptr %in6
  %r6 = call i32 @select_i32(ptr %p, i32 %r5, i32 %x6)
  %in7 = getelementptr i32, ptr %in, i64 7
  %x7 = load i32, ptr %in7
  %r7 = call i32 @select_i32(ptr %p, i32 %r6, i32 %x7)
  %in8 = getelementptr i32, ptr %in, i64 8
  %x8 = load i32, ptr %in8
  %r8 = call i32 @select_i32(ptr %p, i32 %r7, i32 %x8)
  %in9 = getelementptr i32, ptr %in, i64 9
  %x9 = load i32, ptr %in9
  %r9 = call i32 @select_i32(ptr %p, i32 %r8, i32 %x9)
  %in10 = getelementptr i32, ptr %in, i64 10
  %x10 = load i32, ptr %in10
  %r10 = call i32 @select_i32(ptr %p, i32 %r9, i32 %x10)
  %in11 = getelementptr i32, ptr %in, i64 11
  %x11 = load i32, ptr %in11
  %r11 = call i32 @select_i32(ptr %p, i32 %r10, i32 %x11)
  %in12 = getelementptr i32, ptr %in, i64 12
  %x12 = load i32, ptr %in12
  %r12 = call i32 @select_i32(ptr %p, i32 %r11, i32 %x12)
  ret i32 %r12
}
