; RUN: llc -mtriple=aarch64-pc-windows-msvc -O2 -verify-machineinstrs \
; RUN:   %s -o - | FileCheck %s
; RUN: llc -mtriple=aarch64-pc-windows-msvc -O2 -verify-machineinstrs \
; RUN:   -filetype=obj %s -o %t.obj

; The two traps have identical instructions but different unwind states.
; The trap after the call must be inside the unwind range that restores LR
; and SP. The other trap must remain outside that range.
define i32 @trap_with_or_without_frame(i32 %a, i32 %b) nounwind uwtable {
; CHECK-LABEL: trap_with_or_without_frame:
; CHECK-NOT: .seh_proc
; CHECK: cbnz w0, [[FRAMED:\.LBB[0-9_]+]]
; CHECK: cbnz w1, [[FRAMELESS:\.LBB[0-9_]+]]
; CHECK: mov w0, wzr
; CHECK-NEXT: ret
; CHECK-NEXT: [[FRAMED]]:
; CHECK-NEXT: .seh_proc trap_with_or_without_frame
; CHECK-NEXT: str x30, [sp, #-16]!
; CHECK-NEXT: .seh_save_reg_x x30, 16
; CHECK-NEXT: .seh_endprologue
; CHECK-NEXT: bl bar
; CHECK-NEXT: brk #0x1
; CHECK-NEXT: .seh_endfunclet
; CHECK-NEXT: .seh_endproc
; CHECK-NEXT: [[FRAMELESS]]:
; CHECK-NEXT: brk #0x1
entry:
  %has_call = icmp ne i32 %a, 0
  br i1 %has_call, label %call_and_trap, label %no_call

call_and_trap:
  call void @bar()
  call void @llvm.trap()
  unreachable

no_call:
  %has_trap = icmp ne i32 %b, 0
  br i1 %has_trap, label %trap, label %exit

trap:
  call void @llvm.trap()
  unreachable

exit:
  ret i32 0
}

; Tail merging remains enabled within one unwind state: the two frameless
; paths share a BRK, even though one executes a NOP first.
define i32 @merge_frameless_traps(i32 %a, i32 %b, i32 %c) nounwind uwtable {
; CHECK-LABEL: merge_frameless_traps:
; CHECK-NOT: .seh_proc
; CHECK: cbnz w0, [[CALL_AND_TRAP:\.LBB[0-9_]+]]
; CHECK: cbnz w1, [[FRAMELESS_WITH_NOP:\.LBB[0-9_]+]]
; CHECK: cbnz w2, [[SHARED_TRAP:\.LBB[0-9_]+]]
; CHECK: mov w0, wzr
; CHECK-NEXT: ret
; CHECK-NEXT: [[CALL_AND_TRAP]]:
; CHECK-NEXT: .seh_proc merge_frameless_traps
; CHECK-NEXT: str x30, [sp, #-16]!
; CHECK-NEXT: .seh_save_reg_x x30, 16
; CHECK-NEXT: .seh_endprologue
; CHECK-NEXT: bl bar
; CHECK-NEXT: brk #0x1
; CHECK-NEXT: .seh_endfunclet
; CHECK-NEXT: .seh_endproc
; CHECK-NEXT: [[FRAMELESS_WITH_NOP]]:
; CHECK-NEXT: //APP
; CHECK-NEXT: nop
; CHECK-NEXT: //NO_APP
; CHECK-NEXT: [[SHARED_TRAP]]:
; CHECK-NEXT: brk #0x1
; CHECK-NOT: brk
entry:
  %has_call = icmp ne i32 %a, 0
  br i1 %has_call, label %call_and_trap, label %no_call

call_and_trap:
  call void @bar()
  call void @llvm.trap()
  unreachable

no_call:
  %first = icmp ne i32 %b, 0
  br i1 %first, label %trap_with_nop, label %check_second

check_second:
  %second = icmp ne i32 %c, 0
  br i1 %second, label %trap, label %exit

trap_with_nop:
  call void asm sideeffect "nop", ""()
  call void @llvm.trap()
  unreachable

trap:
  call void @llvm.trap()
  unreachable

exit:
  ret i32 0
}

declare void @bar()
declare void @llvm.trap()
