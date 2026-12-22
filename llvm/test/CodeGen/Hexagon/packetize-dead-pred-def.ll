; RUN: llc -mtriple=hexagon-unknown-linux-musl -O2 < %s | FileCheck %s

; A conditional (predicated) definition of a register must not be packetized
; together with an unconditional definition of the same register, even when
; both definitions are dead. Doing so produces a packet that defines the
; register more than once, which is illegal and gets mis-encoded with the
; wrong parse bits (the packet never closes), disassembling as <unknown>.

; The predicated load and the absolute load must end up in different packets,
; so a packet boundary '}' appears between them.

; CHECK: if ({{!?}}p{{[0-9]+}}.new) r0 = memw(
; CHECK: }
; CHECK: r0 = memw(##0)

define void @rcu_pending(ptr %rcu_pending_user, i1 %tobool.not) {
entry:
  br i1 %tobool.not, label %lor.rhs, label %lor.end

lor.rhs:                                          ; preds = %entry
  %0 = load volatile i32, ptr %rcu_pending_user, align 4
  br label %lor.end

lor.end:                                          ; preds = %lor.rhs, %entry
  %1 = load volatile i32, ptr null, align 4
  ret void
}
