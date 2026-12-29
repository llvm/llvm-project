; RUN: llc -mtriple=aarch64 -pass-remarks=early-ifcvt -o /dev/null %s 2>&1 | FileCheck %s --check-prefix=OFF --allow-empty
; RUN: llc -mtriple=aarch64 -mcpu=neoverse-v2 -mattr=+enable-conditional-cascade-conversion -pass-remarks=early-ifcvt -o /dev/null %s 2>&1 | FileCheck %s --check-prefix=ON

; ON: remark: <unknown>:0:0: performing cascade if-conversion on 3 blocks
; OFF-NOT: cascade if-conversion

define i32 @product_while_positive(ptr %p, i32 %n) {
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

!0 = !{!"branch_weights", i32 1, i32 1}
