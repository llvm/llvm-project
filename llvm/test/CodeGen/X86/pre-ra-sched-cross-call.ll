; RUN: llc -mtriple=i686-linux-gnu -O2 -pre-RA-sched=list-burr -verify-machineinstrs < %s | FileCheck %s --check-prefix=X86-BURR
; RUN: llc -mtriple=x86_64-linux-gnu -O2 -pre-RA-sched=source -verify-machineinstrs < %s | FileCheck %s --check-prefix=X64-SOURCE
;
; 1) i686 list-burr: interval-level physical register backtracking must not add
;    artificial edges that pull unrelated instructions across an unscheduled
;    call.  Doing so defeats X86CallFrameOptimization (losing call-argument
;    pushl instructions) and grows the stack frame from 172 to 204 bytes.
; 2) x86_64 source (default pre-RA scheduler): interval backtracking avoids
;    duplicating `testb $64, %al` across the 128-bit shift consumers (3 instead
;    of 5).

; X86-BURR-LABEL: cross_call_physreg_interval:
; X86-BURR:       subl $172, %esp
; X86-BURR:       pushl
; X86-BURR:       pushl
; X86-BURR:       pushl
; X86-BURR:       pushl
; X86-BURR:       calll __umoddi3
; X86-BURR:       pushl
; X86-BURR:       pushl
; X86-BURR:       pushl
; X86-BURR:       pushl
; X86-BURR:       calll __udivdi3
;
; X64-SOURCE-LABEL: cross_call_physreg_interval:
; X64-SOURCE:       testb $64, %al
; X64-SOURCE:       testb $64, %al
; X64-SOURCE:       testb $64, %al
; X64-SOURCE-NOT:   testb $64, %al
; X64-SOURCE:       retq
define i64 @cross_call_physreg_interval(i64 %a0, i64 %a1, i64 %a2, i64 %a3, i64 %a4, i64 %a5, i64 %a6, i64 %a7) {
entry:
  %x0 = zext i64 %a0 to i128
  %x1 = zext i64 %a1 to i128
  %x2 = zext i64 %a2 to i128
  %x3 = zext i64 %a3 to i128
  %w1 = add i128 %x0, %x1
  %w2 = sub i128 %w1, %x2
  %wcnt0 = zext i64 %a4 to i128
  %wcnt = and i128 %wcnt0, 127
  %wsh = shl i128 %w1, %wcnt
  %wlr = lshr i128 %w2, %wcnt
  %was = ashr i128 %wsh, %wcnt
  %wadd = add i128 %wsh, %was
  %wcmp = icmp ult i128 %wadd, %wlr
  %wsel = select i1 %wcmp, i128 %wadd, i128 %wlr
  %wfin = add i128 %wsel, %x3
  %t0 = trunc i128 %wfin to i64
  %thi = lshr i128 %wfin, 64
  %t1 = trunc i128 %thi to i64
  %t2 = trunc i128 %wsel to i64
  %cnt = and i64 %a5, 63
  %sh = ashr i64 %t0, %cnt
  %lr = lshr i64 %t1, %cnt
  %as = ashr i64 %t2, %cnt
  %div = or i64 %a6, 1
  %q = udiv i64 %sh, %div
  %rem = urem i64 %lr, %div
  %m1 = mul i64 %q, %as
  %m2 = mul i64 %rem, %t0
  %cmp = icmp ult i64 %t0, %t1
  %s1 = select i1 %wcmp, i64 %t0, i64 %t1
  %s2 = select i1 %cmp, i64 %q, i64 %m1
  %s3 = select i1 %wcmp, i64 %m2, i64 %rem
  %s4 = select i1 %cmp, i64 %sh, i64 %as
  %u1 = add i64 %s1, %s2
  %u2 = xor i64 %u1, %s3
  %u3 = add i64 %u2, %s4
  %u4 = xor i64 %u3, %t2
  %u5 = add i64 %u4, %q
  %u6 = xor i64 %u5, %rem
  %u7 = add i64 %u6, %m1
  %ex7 = xor i64 %u7, %a7
  ret i64 %ex7
}
