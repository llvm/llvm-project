; RUN: llc < %s -mtriple=x86_64-unknown-unknown -mattr=+acev1 -O0 \
; RUN:   -verify-machineinstrs | FileCheck %s --check-prefixes=CHECK,UNHOISTED
; RUN: llc < %s -mtriple=x86_64-unknown-unknown -mattr=+acev1 -O1 \
; RUN:   -verify-machineinstrs | FileCheck %s --check-prefixes=CHECK,HOISTED
; RUN: llc < %s -mtriple=x86_64-unknown-unknown -mattr=+acev1 -O2 \
; RUN:   -verify-machineinstrs | FileCheck %s --check-prefixes=CHECK,HOISTED

; LDTILECFG runs bsr_init(), so a config that the compiler inserts between a
; BSR write of the user's and a read of that value discards it. The config
; cannot move above the write, so spill the register around it instead.

; A call makes the tile config volatile, so the config after it resets the BSR
; at every optimisation level. This is the shape that hoisting cannot fix.
; CHECK-LABEL: across_call:
; CHECK:      bsrmovf
; CHECK:      callq   bar
; CHECK:      bsrmovh %bsr0, [[HI:[0-9]+\(%rsp\)]]
; CHECK-NEXT: bsrmovl %bsr0, [[LO:[0-9]+\(%rsp\)]]
; CHECK-NEXT: ldtilecfg
; CHECK-NEXT: bsrmovh [[HI]], %bsr0
; CHECK-NEXT: bsrmovl [[LO]], %bsr0
; CHECK:      top4mx
define void @across_call(ptr %out, <64 x i8> %hi, <64 x i8> %lo) nounwind {
  call void @llvm.x86.acev1.bsr0movf(<64 x i8> %hi, <64 x i8> %lo)
  call void @bar()
  %t = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %d = call x86_amx @llvm.x86.acev1.top4mxbf8ps.internal(i16 16, i16 64, i8 0, x86_amx %t, <64 x i8> %hi, <64 x i8> %lo)
  %r = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %d, i32 0)
  store volatile <16 x i32> %r, ptr %out, align 64
  ret void
}

; The remaining shapes only need the spill at -O0, where the config goes at the
; head of each block that uses tiles. -O1 and above hoist one config above the
; write, so the value is never at risk.

; A loop body reconfigures on every iteration, so the spill lands in the loop.
; CHECK-LABEL: in_a_loop:
; UNHOISTED:      bsrmovh %bsr0, [[LHI:[0-9]+\(%rsp\)]]
; UNHOISTED-NEXT: bsrmovl %bsr0, [[LLO:[0-9]+\(%rsp\)]]
; UNHOISTED-NEXT: ldtilecfg
; UNHOISTED-NEXT: bsrmovh [[LHI]], %bsr0
; UNHOISTED-NEXT: bsrmovl [[LLO]], %bsr0
; HOISTED-NOT:   bsrmovh %bsr0,
define void @in_a_loop(ptr %out, i32 %n, <64 x i8> %hi, <64 x i8> %lo) nounwind {
entry:
  call void @llvm.x86.acev1.bsr0movf(<64 x i8> %hi, <64 x i8> %lo)
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %t = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %d = call x86_amx @llvm.x86.acev1.top4mxbf8ps.internal(i16 16, i16 64, i8 0, x86_amx %t, <64 x i8> %hi, <64 x i8> %lo)
  %r = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %d, i32 0)
  store volatile <16 x i32> %r, ptr %out, align 64
  %i.next = add i32 %i, 1
  %c = icmp slt i32 %i.next, %n
  br i1 %c, label %loop, label %exit

exit:
  ret void
}

; Both arms of an if-else get their own config, so both get their own spill.
; CHECK-LABEL: in_both_arms:
; UNHOISTED:     bsrmovh %bsr0,
; UNHOISTED:     ldtilecfg
; UNHOISTED:     bsrmovh {{[0-9]+}}(%rsp), %bsr0
; HOISTED-NOT:   bsrmovh %bsr0,
define void @in_both_arms(ptr %out, i1 %c, <64 x i8> %hi, <64 x i8> %lo) nounwind {
entry:
  call void @llvm.x86.acev1.bsr0movf(<64 x i8> %hi, <64 x i8> %lo)
  br i1 %c, label %then, label %else

then:
  %t0 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %d0 = call x86_amx @llvm.x86.acev1.top4mxbf8ps.internal(i16 16, i16 64, i8 0, x86_amx %t0, <64 x i8> %hi, <64 x i8> %lo)
  %r0 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %d0, i32 0)
  store volatile <16 x i32> %r0, ptr %out, align 64
  br label %exit

else:
  %t1 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %d1 = call x86_amx @llvm.x86.acev1.top4mxhf8ps.internal(i16 16, i16 64, i8 0, x86_amx %t1, <64 x i8> %hi, <64 x i8> %lo)
  %r1 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %d1, i32 0)
  store volatile <16 x i32> %r1, ptr %out, align 64
  br label %exit

exit:
  ret void
}

; A tile use in a later block is the same hazard without any branch of its own.
; CHECK-LABEL: config_in_a_later_block:
; UNHOISTED:     bsrmovh %bsr0,
; UNHOISTED:     ldtilecfg
; UNHOISTED:     bsrmovh {{[0-9]+}}(%rsp), %bsr0
; HOISTED-NOT:   bsrmovh %bsr0,
define void @config_in_a_later_block(ptr %out, i1 %c, <64 x i8> %hi, <64 x i8> %lo) nounwind {
entry:
  call void @llvm.x86.acev1.bsr0movf(<64 x i8> %hi, <64 x i8> %lo)
  br i1 %c, label %tile, label %exit

tile:
  %t = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %d = call x86_amx @llvm.x86.acev1.top4mxbf8ps.internal(i16 16, i16 64, i8 0, x86_amx %t, <64 x i8> %hi, <64 x i8> %lo)
  %r = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %d, i32 0)
  store volatile <16 x i32> %r, ptr %out, align 64
  br label %exit

exit:
  ret void
}

; The cases below need no spill at either level.

; A write in a sibling arm never runs before the config, so there is nothing
; to preserve even though the write comes first in the block layout.
; CHECK-LABEL: sibling_arms:
; CHECK-NOT: bsrmovh %bsr0,
define void @sibling_arms(ptr %out, i1 %c, <64 x i8> %hi, <64 x i8> %lo) nounwind {
entry:
  br i1 %c, label %bsr, label %tile

bsr:
  call void @llvm.x86.acev1.bsr0movf(<64 x i8> %hi, <64 x i8> %lo)
  br label %exit

tile:
  %t = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %r = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %t, i32 0)
  store volatile <16 x i32> %r, ptr %out, align 64
  br label %exit

exit:
  ret void
}

; Writing the scales again after the call already replaces the reset value, so
; the read never sees what the config discarded.
; CHECK-LABEL: rewritten_after_call:
; CHECK-NOT: bsrmovh %bsr0,
define void @rewritten_after_call(ptr %out, <64 x i8> %hi, <64 x i8> %lo) nounwind {
  call void @llvm.x86.acev1.bsr0movf(<64 x i8> %hi, <64 x i8> %lo)
  call void @bar()
  call void @llvm.x86.acev1.bsr0movf(<64 x i8> %hi, <64 x i8> %lo)
  %t = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %d = call x86_amx @llvm.x86.acev1.top4mxbf8ps.internal(i16 16, i16 64, i8 0, x86_amx %t, <64 x i8> %hi, <64 x i8> %lo)
  %r = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %d, i32 0)
  store volatile <16 x i32> %r, ptr %out, align 64
  ret void
}

; The integer outer products take no scales, so a config that resets them
; after the write does no harm.
; CHECK-LABEL: value_never_read:
; CHECK-NOT: bsrmovh %bsr0,
define void @value_never_read(ptr %out, <64 x i8> %hi, <64 x i8> %lo) nounwind {
  call void @llvm.x86.acev1.bsr0movf(<64 x i8> %hi, <64 x i8> %lo)
  call void @bar()
  %t = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %d = call x86_amx @llvm.x86.acev1.top4buud.internal(i16 16, i16 64, x86_amx %t, <64 x i8> %hi, <64 x i8> %lo)
  %r = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %d, i32 0)
  store volatile <16 x i32> %r, ptr %out, align 64
  ret void
}

declare void @bar()
declare void @llvm.x86.acev1.bsr0movf(<64 x i8>, <64 x i8>)
declare x86_amx @llvm.x86.acev1.tilezero.internal(i16, i16)
declare x86_amx @llvm.x86.acev1.top4buud.internal(i16, i16, x86_amx, <64 x i8>, <64 x i8>)
declare x86_amx @llvm.x86.acev1.top4mxbf8ps.internal(i16, i16, i8, x86_amx, <64 x i8>, <64 x i8>)
declare x86_amx @llvm.x86.acev1.top4mxhf8ps.internal(i16, i16, i8, x86_amx, <64 x i8>, <64 x i8>)
declare <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16, i16, x86_amx, i32)
