; RUN: llc -mtriple=x86_64-- -stop-after=finalize-isel -verify-machineinstrs < %s | FileCheck %s

; With INLINEASM_BR a terminator, ISel emits nothing after it but the branch to
; the default destination. Each successor reads the asm's outputs at its top:
; a virtual register def is used directly, and a physical register or EFLAGS is
; live-in to every successor and copied out there.
;
; The checks are hand-written so that they state the invariant. Regenerate them
; with update_mir_test_checks.py once they pass.

declare void @use(i32)
declare void @use8(i8)
declare void @use128(i128)

define void @test_vreg_output() {
; CHECK-LABEL: name: test_vreg_output
; CHECK:       bb.0.entry:
; CHECK:         INLINEASM_BR &"", attdialect, regdef:{{[A-Z0-9_]+}}, def [[R:%[0-9]+]], imm, %bb.2
; CHECK-NEXT:    JMP_1 %bb.1
; CHECK:       bb.1.a:
; CHECK:         $edi = COPY [[R]]
; CHECK:       bb.2.b
; CHECK:         $edi = COPY [[R]]
entry:
  %r = callbr i32 asm "", "=r,!i"() to label %a [label %b]
a:
  call void @use(i32 %r)
  ret void
b:
  call void @use(i32 %r)
  ret void
}

define void @test_fixed_reg_output() {
; CHECK-LABEL: name: test_fixed_reg_output
; CHECK:       bb.0.entry:
; CHECK:         INLINEASM_BR &"", attdialect, regdef, implicit-def $eax, imm, %bb.2
; CHECK-NEXT:    JMP_1 %bb.1
; CHECK:       bb.1.a:
; CHECK:         liveins: $eax
; CHECK:         {{%[0-9]+}}:gr32 = COPY {{(killed )?}}$eax
; CHECK:       bb.2.b
; CHECK:         liveins: $eax
; CHECK:         {{%[0-9]+}}:gr32 = COPY {{(killed )?}}$eax
entry:
  %r = callbr i32 asm "", "={eax},!i"() to label %a [label %b]
a:
  call void @use(i32 %r)
  ret void
b:
  call void @use(i32 %r)
  ret void
}

; Clang adds the flags clobber to every x86 asm. Without it, a flag output
; fails the verifier even in a plain call asm.
define void @test_flag_output() {
; CHECK-LABEL: name: test_flag_output
; CHECK:       bb.0.entry:
; CHECK:         INLINEASM_BR &"", {{.*}}, imm, %bb.2, {{.*}}implicit-def early-clobber $eflags
; CHECK-NEXT:    JMP_1 %bb.1
; CHECK:       bb.1.a:
; CHECK:         liveins: $eflags
; CHECK:         SETCCr 4, implicit $eflags
; CHECK:       bb.2.b
; CHECK:         liveins: $eflags
; CHECK:         SETCCr 4, implicit $eflags
entry:
  %r = callbr i8 asm "", "={@ccz},!i,~{dirflag},~{fpsr},~{flags}"() to label %a [label %b]
a:
  call void @use8(i8 %r)
  ret void
b:
  call void @use8(i8 %r)
  ret void
}

define void @test_i128_output() {
; CHECK-LABEL: name: test_i128_output
; CHECK:       bb.0.entry:
; CHECK:         INLINEASM_BR &"", attdialect, regdef:{{[A-Z0-9_]+}} ops:2, def [[LO:%[0-9]+]], def [[HI:%[0-9]+]], imm, %bb.2
; CHECK-NEXT:    JMP_1 %bb.1
; CHECK:       bb.1.a:
; CHECK:         $rdi = COPY [[LO]]
; CHECK-NEXT:    $rsi = COPY [[HI]]
; CHECK:       bb.2.b
; CHECK:         $rdi = COPY [[LO]]
; CHECK-NEXT:    $rsi = COPY [[HI]]
entry:
  %r = callbr i128 asm "", "=r,!i"() to label %a [label %b]
a:
  call void @use128(i128 %r)
  ret void
b:
  call void @use128(i128 %r)
  ret void
}

define void @test_struct_two_outputs() {
; CHECK-LABEL: name: test_struct_two_outputs
; CHECK:       bb.0.entry:
; CHECK:         INLINEASM_BR &"", attdialect, regdef:{{[A-Z0-9_]+}}, def [[X:%[0-9]+]], regdef:{{[A-Z0-9_]+}}, def [[Y:%[0-9]+]], imm, %bb.2
; CHECK-NEXT:    JMP_1 %bb.1
; CHECK:       bb.1.a:
; CHECK:         $edi = COPY [[X]]
; CHECK:       bb.2.b
; CHECK:         $edi = COPY [[Y]]
entry:
  %r = callbr { i32, i32 } asm "", "=r,=r,!i"() to label %a [label %b]
a:
  %x = extractvalue { i32, i32 } %r, 0
  call void @use(i32 %x)
  ret void
b:
  %y = extractvalue { i32, i32 } %r, 1
  call void @use(i32 %y)
  ret void
}

; A callbr with no indirect destinations still lowers to INLINEASM_BR, so its
; default destination reads the output too.
define void @test_no_indirect_dests() {
; CHECK-LABEL: name: test_no_indirect_dests
; CHECK:       bb.0.entry:
; CHECK:         INLINEASM_BR &"", attdialect, regdef:{{[A-Z0-9_]+}}, def [[R:%[0-9]+]]
; CHECK-NEXT:    JMP_1 %bb.1
; CHECK:       bb.1.a:
; CHECK:         $edi = COPY [[R]]
entry:
  %r = callbr i32 asm "", "=r"() to label %a []
a:
  call void @use(i32 %r)
  ret void
}
