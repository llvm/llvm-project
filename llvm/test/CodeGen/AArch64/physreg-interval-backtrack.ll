; RUN: llc -mtriple=aarch64-linux-gnu -O2 -pre-RA-sched=list-burr -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=aarch64-linux-gnu -O2 -pre-RA-sched=list-hybrid -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=aarch64-linux-gnu -O2 -pre-RA-sched=list-ilp -verify-machineinstrs < %s | FileCheck %s

; Verify that interval-level physical register interference backtracking in
; ScheduleDAGRRList places interfering defs cleanly outside the live-register
; interval (Clean-After / Clean-Before), avoiding a redundant duplication of
; `subs x*, x0, x1` (2 instead of 3 under list-burr and list-hybrid, while
; keeping 2 under list-ilp).

declare { i64, i1 } @llvm.uadd.with.overflow.i64(i64, i64)
declare { i64, i1 } @llvm.usub.with.overflow.i64(i64, i64)

define i64 @physreg_interval_before(i64 %a0, i64 %a1, i64 %a2, i64 %a5, i64 %a6) {
; CHECK-LABEL: physreg_interval_before:
; CHECK:       subs {{x[0-9]+}}, x0, x1
; CHECK:       subs {{x[0-9]+}}, x0, x1
; CHECK-NOT:   subs {{x[0-9]+}}, x0, x1
; CHECK:       ret
entry:
  %c1 = call { i64, i1 } @llvm.usub.with.overflow.i64(i64 %a0, i64 %a1)
  %v1 = extractvalue { i64, i1 } %c1, 0
  %f1 = extractvalue { i64, i1 } %c1, 1
  %cnt = and i64 %a5, 63
  %sh = ashr i64 %v1, %cnt
  %lr = lshr i64 %a2, %cnt
  %c2 = call { i64, i1 } @llvm.uadd.with.overflow.i64(i64 %a2, i64 %v1)
  %v2 = extractvalue { i64, i1 } %c2, 0
  %f2 = extractvalue { i64, i1 } %c2, 1
  %as = ashr i64 %v2, %cnt
  %c3 = call { i64, i1 } @llvm.uadd.with.overflow.i64(i64 %v2, i64 %sh)
  %v3 = extractvalue { i64, i1 } %c3, 0
  %f3 = extractvalue { i64, i1 } %c3, 1
  %div = or i64 %a6, 1
  %q = udiv i64 %v3, %div
  %rem = urem i64 %lr, %div
  %m1 = mul i64 %q, %as
  %m2 = mul i64 %rem, %sh
  %s1 = select i1 %f1, i64 %v2, i64 %v1
  %s2 = select i1 %f2, i64 %v3, i64 %v2
  %s3 = select i1 %f3, i64 %sh, i64 %as
  %cnd = icmp ult i64 %s1, %s2
  %s4 = select i1 %cnd, i64 %q, i64 %m1
  %s5 = select i1 %f1, i64 %m2, i64 %rem
  %s6 = select i1 %cnd, i64 %s4, i64 %s5
  %u1 = add i64 %s1, %s6
  %u2 = xor i64 %u1, %s3
  %u3 = add i64 %u2, %q
  %u4 = xor i64 %u3, %rem
  %zf1 = zext i1 %f1 to i64
  %zf2 = zext i1 %f2 to i64
  %zf3 = zext i1 %f3 to i64
  %u5 = add i64 %u4, %zf1
  %u6 = xor i64 %u5, %zf2
  %u7 = add i64 %u6, %zf3
  ret i64 %u7
}
