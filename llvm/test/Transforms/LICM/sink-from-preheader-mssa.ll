; RUN: opt -passes='print<memoryssa-walker>,loop-mssa(licm),print<memoryssa>' -verify-memoryssa -disable-output < %s 2>&1 | FileCheck %s
; RUN: opt -passes='loop-mssa(simple-loop-unswitch<nontrivial>),loop-mssa(licm),print<memoryssa>' \
; RUN:   -verify-memoryssa -disable-output < %s 2>&1 | FileCheck %s --check-prefix=OUTDATED

@p = global i32 0
@q = global i32 0

; The walker printer optimizes the MemoryUses, so the loads have different
; defining accesses before LICM. The same unoptimized defining access reaches
; both at the beginning of the exit block.
define i32 @test_sink_different_clobbers(i1 %cond) {
; Before LICM:
; CHECK-LABEL: MemorySSA (walker) for function: test_sink_different_clobbers
; CHECK:       ; [[P_DEF:[0-9]+]] = MemoryDef(liveOnEntry)
; CHECK-NEXT:    store i32 1, ptr @p, align 4
; CHECK:       ; [[Q_DEF:[0-9]+]] = MemoryDef([[P_DEF]])
; CHECK-NEXT:    store i32 2, ptr @q, align 4
; CHECK:       ; MemoryUse([[Q_DEF]])
; CHECK-NEXT:    %load.q = load i32, ptr @q, align 4
; CHECK:       ; MemoryUse([[P_DEF]])
; CHECK-NEXT:    %load.p = load i32, ptr @p, align 4
; CHECK:       loop:
;
; After LICM:
; CHECK-LABEL: MemorySSA for function: test_sink_different_clobbers
; CHECK:       ; [[P_DEF:[0-9]+]] = MemoryDef(liveOnEntry)
; CHECK-NEXT:    store i32 1, ptr @p, align 4
; CHECK:       ; [[Q_DEF:[0-9]+]] = MemoryDef([[P_DEF]])
; CHECK-NEXT:    store i32 2, ptr @q, align 4
; CHECK:       exit:
; CHECK:       ; MemoryUse([[Q_DEF]])
; CHECK-NEXT:    %load.q = load i32, ptr @q, align 4
; CHECK:       ; MemoryUse([[Q_DEF]])
; CHECK-NEXT:    %load.p = load i32, ptr @p, align 4
;
entry:
  store i32 1, ptr @p
  store i32 2, ptr @q
  %load.q = load i32, ptr @q
  %load.p = load i32, ptr @p
  br label %loop

loop:
  br i1 %cond, label %loop, label %exit

exit:
  %add = add i32 %load.p, %load.q
  ret i32 %add
}

; Check that sinking from the preheader does not crash when MemorySSA is
; outdated. After SimpleLoopUnswitch, the call to @bar no longer accesses
; memory, but MemorySSA still has the access of the original indirect call.

declare i32 @bar() nounwind willreturn memory(none)
declare void @use(i32)
declare i1 @cond()

; The outdated access is a MemoryDef.
define void @outdated_memory_def(i1 %arg, ptr %arg1, i32 %n) {
; OUTDATED-LABEL: MemorySSA for function: outdated_memory_def
; OUTDATED:       start.split:
; OUTDATED-NEXT:  ; {{[0-9]+}} = MemoryDef(liveOnEntry)
; OUTDATED-NEXT:    %i3 = call i32 @bar()
; OUTDATED:       inner.exit:
; OUTDATED-NEXT:  ; {{[0-9]+}} = MemoryDef({{[0-9]+}})
; OUTDATED-NEXT:    call void @use(i32 %i3)
;
start:
  br label %outer

outer:
  %i = select i1 %arg, ptr %arg1, ptr @bar
  %i3 = call i32 %i()
  br label %inner

inner:
  %iv = phi i32 [ 0, %outer ], [ %iv.next, %inner ]
  %iv.next = add i32 %iv, 1
  %c = icmp slt i32 %iv.next, %n
  br i1 %c, label %inner, label %inner.exit

inner.exit:
  call void @use(i32 %i3)
  %oc = call i1 @cond()
  br i1 %oc, label %outer, label %ret

ret:
  ret void
}

; The outdated access is a MemoryUse, and it is not the first one to be sunk.
define void @outdated_memory_use(i1 %arg, ptr %arg1, ptr %p, i32 %n) {
; OUTDATED-LABEL: MemorySSA for function: outdated_memory_use
; OUTDATED:       start.split:
; OUTDATED-NEXT:    %i3 = call i32 @bar()
; OUTDATED:       outer:
; OUTDATED-NEXT:  ; [[PHI:[0-9]+]] = MemoryPhi(
; OUTDATED:       inner.exit:
; OUTDATED-NEXT:  ; MemoryUse([[PHI]])
; OUTDATED-NEXT:    %ld = load i32, ptr %p, align 4
;
start:
  br label %outer

outer:
  %i = select i1 %arg, ptr %arg1, ptr @bar
  %i3 = call i32 %i() nounwind willreturn memory(read)
  %ld = load i32, ptr %p
  br label %inner

inner:
  %iv = phi i32 [ 0, %outer ], [ %iv.next, %inner ]
  %iv.next = add i32 %iv, 1
  %c = icmp slt i32 %iv.next, %n
  br i1 %c, label %inner, label %inner.exit

inner.exit:
  call void @use(i32 %i3)
  call void @use(i32 %ld)
  %oc = call i1 @cond()
  br i1 %oc, label %outer, label %ret

ret:
  ret void
}
