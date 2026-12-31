; RUN: llc -O2 -mattr=+sve -aarch64-enable-compact-region-split-cost=true %s -o - | FileCheck %s --check-prefix=COMPACT
; RUN: llc -O2 -mattr=+sve -aarch64-enable-compact-region-split-cost=false %s -o - | FileCheck %s --check-prefix=GLOBAL

; %k is live throughout the loop nest, but the outer loop has a call that clobbers
; Z registers.
; Compact region spilling should allow us to reload %k before the conditional inner loop,
; instead of reloading it at each iteration.


; COMPACT-LABEL: repro:
; COMPACT:       str z{{[0-9]+}}, [sp]
; COMPACT:       bl clobber
; COMPACT-NOT:   ldr z{{[0-9]+}}, [sp]
; COMPACT:       // %vector.loop.preheader
; COMPACT:       ldr [[K:z[0-9]+]], [sp]
; COMPACT:       // %vector.loop{{$}}
; COMPACT-NOT:   ldr z{{[0-9]+}}, [sp]
; COMPACT:       add {{z[0-9]+}}.d, {{z[0-9]+}}.d, [[K]].d
; COMPACT:       ret
;
; GLOBAL-LABEL: repro:
; GLOBAL:       str [[K:z[0-9]+]], [sp]
; GLOBAL:       bl clobber
; GLOBAL-NEXT:  ldr [[K]], [sp]
; GLOBAL-NEXT:  b {{.LBB[0-9]+_[0-9]+}}
; GLOBAL:       // %vector.loop.preheader
; GLOBAL-NOT:   ldr z{{[0-9]+}}, [sp]
; GLOBAL:       // %vector.loop{{$}}
; GLOBAL:       add {{z[0-9]+}}.d, {{z[0-9]+}}.d, [[K]].d
;
target triple = "aarch64-unknown-linux-gnu"

declare void @clobber()

define void @repro(ptr %constant, ptr %output,
                   i64 %rounds, i64 %calls, i64 %blocks) {
entry:
  %k = load volatile <vscale x 2 x i64>, ptr %constant, align 8
  br label %outer

outer:
  %r = phi i64 [ 0, %entry ], [ %r.next, %outer.latch ]
  br label %call.loop

call.loop:
  %c = phi i64 [ 0, %outer ], [ %c.next, %call.latch ]
  %bit = and i64 %c, 1
  %skip = icmp eq i64 %bit, 0
  br i1 %skip, label %call.latch, label %call

call:
  call void @clobber()
  br label %call.latch

call.latch:
  %c.next = add i64 %c, 1
  %call.again = icmp ne i64 %c.next, %calls
  br i1 %call.again, label %call.loop, label %vector.preheader

vector.preheader:
  br label %vector.loop

vector.loop:
  %i = phi i64 [ 0, %vector.preheader ], [ %i.next, %vector.loop ]
  %dst = getelementptr <vscale x 2 x i64>, ptr %output, i64 %i
  %x = load <vscale x 2 x i64>, ptr %dst, align 8
  %y = add <vscale x 2 x i64> %x, %k
  store <vscale x 2 x i64> %y, ptr %dst, align 8
  %i.next = add i64 %i, 1
  %vector.again = icmp ne i64 %i.next, %blocks
  br i1 %vector.again, label %vector.loop, label %outer.latch

outer.latch:
  %r.next = add i64 %r, 1
  %outer.again = icmp ne i64 %r.next, %rounds
  br i1 %outer.again, label %outer, label %exit

exit:
  ret void
}
