; RUN: llc -mtriple=aarch64 -mcpu=apple-m1 -asm-verbose=false < %s | FileCheck %s --check-prefixes=COMMON,CHECK
; RUN: llc -mtriple=aarch64 -mcpu=apple-m1 -asm-verbose=false -mattr=-enable-conditional-cascade-conversion < %s | FileCheck %s --check-prefixes=COMMON,NO-CASCADE

; All four branches become selects. Without cascades only the bottom one does.
define i32 @product_while_positive(ptr %p, i32 %n) {
; CHECK-LABEL: product_while_positive:
; CHECK-NOT:   b.lt
; CHECK-COUNT-4: csel
; CHECK-NOT:   b.lt
; CHECK:       ret
;
; NO-CASCADE-LABEL: product_while_positive:
; NO-CASCADE-COUNT-3: b.lt
; NO-CASCADE:     csel
; NO-CASCADE-NOT: csel
; NO-CASCADE:     ret
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %latch ]
  %acc = phi i32 [ 1, %entry ], [ %result, %latch ]
  %idx = zext i32 %i to i64
  %a.addr = getelementptr inbounds <4 x i32>, ptr %p, i64 %idx
  %b.addr = getelementptr inbounds i32, ptr %a.addr, i64 1
  %c.addr = getelementptr inbounds i32, ptr %a.addr, i64 2
  %d.addr = getelementptr inbounds i32, ptr %a.addr, i64 3
  %a = load i32, ptr %a.addr
  %b = load i32, ptr %b.addr
  %c = load i32, ptr %c.addr
  %d = load i32, ptr %d.addr
  %a.pos = icmp sgt i32 %a, 0
  br i1 %a.pos, label %mul.a, label %latch, !prof !0

mul.a:
  %acc.a = mul i32 %acc, %a
  %b.pos = icmp sgt i32 %b, 0
  br i1 %b.pos, label %mul.b, label %latch, !prof !0

mul.b:
  %acc.b = mul i32 %acc.a, %b
  %c.pos = icmp sgt i32 %c, 0
  br i1 %c.pos, label %mul.c, label %latch, !prof !0

mul.c:
  %acc.c = mul i32 %acc.b, %c
  %d.pos = icmp sgt i32 %d, 0
  br i1 %d.pos, label %mul.d, label %latch, !prof !0

mul.d:
  %acc.d = mul i32 %acc.c, %d
  br label %latch

latch:
  %result = phi i32 [ %acc, %loop ], [ %acc.a, %mul.a ], [ %acc.b, %mul.b ], [ %acc.c, %mul.c ], [ %acc.d, %mul.d ]
  %i.next = add nuw i32 %i, 1
  %done = icmp eq i32 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret i32 %result
}

; The store in mul.a cannot be speculated, so the cascade is not converted.
define i32 @not_speculatable(ptr %p, ptr %q, i32 %n) {
; COMMON-LABEL: not_speculatable:
; COMMON-COUNT-3: b.lt
; COMMON:     csel
; COMMON-NOT: csel
; COMMON:     ret
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %latch ]
  %acc = phi i32 [ 1, %entry ], [ %result, %latch ]
  %idx = zext i32 %i to i64
  %a.addr = getelementptr inbounds <4 x i32>, ptr %p, i64 %idx
  %b.addr = getelementptr inbounds i32, ptr %a.addr, i64 1
  %c.addr = getelementptr inbounds i32, ptr %a.addr, i64 2
  %d.addr = getelementptr inbounds i32, ptr %a.addr, i64 3
  %a = load i32, ptr %a.addr
  %b = load i32, ptr %b.addr
  %c = load i32, ptr %c.addr
  %d = load i32, ptr %d.addr
  %a.pos = icmp sgt i32 %a, 0
  br i1 %a.pos, label %mul.a, label %latch, !prof !0

mul.a:
  %acc.a = mul i32 %acc, %a
  store i32 %acc.a, ptr %q
  %b.pos = icmp sgt i32 %b, 0
  br i1 %b.pos, label %mul.b, label %latch, !prof !0

mul.b:
  %acc.b = mul i32 %acc.a, %b
  %c.pos = icmp sgt i32 %c, 0
  br i1 %c.pos, label %mul.c, label %latch, !prof !0

mul.c:
  %acc.c = mul i32 %acc.b, %c
  %d.pos = icmp sgt i32 %d, 0
  br i1 %d.pos, label %mul.d, label %latch, !prof !0

mul.d:
  %acc.d = mul i32 %acc.c, %d
  br label %latch

latch:
  %result = phi i32 [ %acc, %loop ], [ %acc.a, %mul.a ], [ %acc.b, %mul.b ], [ %acc.c, %mul.c ], [ %acc.d, %mul.d ]
  %i.next = add nuw i32 %i, 1
  %done = icmp eq i32 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret i32 %result
}

; The branch in mul.b tests an argument rather than a loaded value, so the
; cascade is not converted.
define i32 @one_branch_not_data_dependent(ptr %p, i32 %x, i32 %n) {
; COMMON-LABEL: one_branch_not_data_dependent:
; COMMON-COUNT-3: b.lt
; COMMON:     csel
; COMMON-NOT: csel
; COMMON:     ret
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %latch ]
  %acc = phi i32 [ 1, %entry ], [ %result, %latch ]
  %idx = zext i32 %i to i64
  %a.addr = getelementptr inbounds <4 x i32>, ptr %p, i64 %idx
  %b.addr = getelementptr inbounds i32, ptr %a.addr, i64 1
  %c.addr = getelementptr inbounds i32, ptr %a.addr, i64 2
  %d.addr = getelementptr inbounds i32, ptr %a.addr, i64 3
  %a = load i32, ptr %a.addr
  %b = load i32, ptr %b.addr
  %c = load i32, ptr %c.addr
  %d = load i32, ptr %d.addr
  %a.pos = icmp sgt i32 %a, 0
  br i1 %a.pos, label %mul.a, label %latch, !prof !0

mul.a:
  %acc.a = mul i32 %acc, %a
  %b.pos = icmp sgt i32 %b, 0
  br i1 %b.pos, label %mul.b, label %latch, !prof !0

mul.b:
  %acc.b = mul i32 %acc.a, %b
  %c.pos = icmp sgt i32 %x, 0
  br i1 %c.pos, label %mul.c, label %latch, !prof !0

mul.c:
  %acc.c = mul i32 %acc.b, %c
  %d.pos = icmp sgt i32 %d, 0
  br i1 %d.pos, label %mul.d, label %latch, !prof !0

mul.d:
  %acc.d = mul i32 %acc.c, %d
  br label %latch

latch:
  %result = phi i32 [ %acc, %loop ], [ %acc.a, %mul.a ], [ %acc.b, %mul.b ], [ %acc.c, %mul.c ], [ %acc.d, %mul.d ]
  %i.next = add nuw i32 %i, 1
  %done = icmp eq i32 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret i32 %result
}

!0 = !{!"branch_weights", i32 1, i32 1}
