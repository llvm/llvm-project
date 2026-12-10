; RUN: opt -passes=constraint-elimination -S %s | FileCheck %s

; A dominating check over one spelling of a flag-less add/sub chain proves a
; guard over an equivalent re-grouping of the same chain; a relation to the
; chain's operands still requires the no-wrap proof.

define i1 @guard_over_commuted_spelling(i64 noundef %src, i64 noundef %i) {
; CHECK-LABEL: @guard_over_commuted_spelling(
entry:
  %offs = add i64 %i, 8
  %offs4 = add i64 %offs, 4
  %c1 = icmp ult i64 %src, %offs
  %c2 = icmp ult i64 %src, %offs4
  %or.cond = or i1 %c1, %c2
  br i1 %or.cond, label %trap, label %cont

trap:
  ret i1 true

cont:
  %offs.re = add i64 8, %i
  %g = icmp ult i64 %src, %offs.re
; CHECK: ret i1 %g
  ret i1 %g
}

define i1 @guard_over_regrouped_chain(i64 noundef %src, i64 noundef %a,
                                      i64 noundef %b) {
; CHECK-LABEL: @guard_over_regrouped_chain(
entry:
  %sum = add i64 %a, %b
  %sum8 = add i64 %sum, 8
  %c1 = icmp ult i64 %src, %sum
  %c2 = icmp ult i64 %src, %sum8
  %or.cond = or i1 %c1, %c2
  br i1 %or.cond, label %trap, label %cont

trap:
  ret i1 true

cont:
  ; (a + 8) + b groups the same terms as (a + b) + 8.
  %re.pre = add i64 %a, 8
  %re = add i64 %re.pre, %b
  %g = icmp ult i64 %src, %re
; CHECK: ret i1 %g
  ret i1 %g
}

define i1 @guard_over_sub_spelling(i64 noundef %src, i64 noundef %i) {
; CHECK-LABEL: @guard_over_sub_spelling(
entry:
  %offs = add i64 %i, -1
  %offs4 = add i64 %offs, 4
  %c1 = icmp ult i64 %src, %offs
  %c2 = icmp ult i64 %src, %offs4
  %or.cond = or i1 %c1, %c2
  br i1 %or.cond, label %trap, label %cont

trap:
  ret i1 true

cont:
  %re = sub i64 %i, 1
  %g = icmp ult i64 %src, %re
; CHECK: ret i1 %g
  ret i1 %g
}

define i1 @guard_over_regrouped_sum_with_smin(i64 noundef %cnt,
                                              i64 noundef %a) {
; CHECK-LABEL: @guard_over_regrouped_sum_with_smin(
entry:
  %mn.raw = call i64 @llvm.smin.i64(i64 %a, i64 100)
  ; The chain terms must be stable across reads; freeze pins the smin result.
  %mn = freeze i64 %mn.raw
  %sum = add i64 %cnt, %mn
  %c1 = icmp sgt i64 %sum, 0
  br i1 %c1, label %trap, label %cont

trap:
  ret i1 true

cont:
  %sum.re = add i64 %mn, %cnt
  %g = icmp sgt i64 %sum.re, 0
; CHECK: ret i1 %g
  ret i1 %g
}

; A sum over different terms is a different sum, whatever its spelling.

define i1 @guard_over_different_sum_not_eliminated(i64 noundef %src,
                                                  i64 noundef %i) {
; CHECK-LABEL: @guard_over_different_sum_not_eliminated(
entry:
  %offs = add i64 %i, 8
  %offs4 = add i64 %offs, 4
  %c1 = icmp ult i64 %src, %offs
  %c2 = icmp ult i64 %src, %offs4
  %or.cond = or i1 %c1, %c2
  br i1 %or.cond, label %trap, label %cont

trap:
  ret i1 true

cont:
  %offs9 = add i64 %i, 9
  %g = icmp ult i64 %src, %offs9
; CHECK: ret i1 %g
  ret i1 %g
}

define i1 @reversed_sub_not_unified(i64 noundef %src, i64 noundef %a,
                                    i64 noundef %b) {
; CHECK-LABEL: @reversed_sub_not_unified(
entry:
  %diff = sub i64 %a, %b
  %diff4 = add i64 %diff, 4
  %c1 = icmp ult i64 %src, %diff
  %c2 = icmp ult i64 %src, %diff4
  %or.cond = or i1 %c1, %c2
  br i1 %or.cond, label %trap, label %cont

trap:
  ret i1 true

cont:
  %rev = sub i64 %b, %a
  %g = icmp ult i64 %src, %rev
; CHECK: ret i1 %g
  ret i1 %g
}

; A wrapping flagged operation is poison exactly where its flag-less spelling
; is not, so a flagged spelling is not bitwise-stable and must not be unified
; with a flag-less one.

define i1 @flagged_spelling_not_unified(i64 noundef %cnt) {
; CHECK-LABEL: @flagged_spelling_not_unified(
entry:
  ; nuw proves no UNSIGNED wrap, so in the signed system the sum stays
  ; opaque: without the flag exclusion the two spellings below would unify.
  %lim = add nuw i64 %cnt, 8
  %c1 = icmp sgt i64 %lim, 100
  br i1 %c1, label %trap, label %cont

trap:
  ret i1 true

cont:
  %lim.re = add i64 %cnt, 8
  %g = icmp sgt i64 %lim.re, 100
; CHECK: ret i1 %g
  ret i1 %g
}

; Two reads of undef may observe different bits, so a chain reading undef has
; no stable spelling at all.

define i1 @undef_term_not_unified(i64 noundef %src, i64 noundef %i) {
; CHECK-LABEL: @undef_term_not_unified(
entry:
  %offs = add i64 %i, undef
  %offs4 = add i64 %offs, 4
  %c1 = icmp ult i64 %src, %offs
  %c2 = icmp ult i64 %src, %offs4
  %or.cond = or i1 %c1, %c2
  br i1 %or.cond, label %trap, label %cont

trap:
  ret i1 true

cont:
  %offs.re = add i64 undef, %i
  %g = icmp ult i64 %src, %offs.re
; CHECK: ret i1 %g
  ret i1 %g
}

define i1 @maybe_undef_term_not_unified(i64 noundef %src, i64 %i) {
; CHECK-LABEL: @maybe_undef_term_not_unified(
entry:
  %offs = add i64 %i, 8
  %offs4 = add i64 %offs, 4
  %c1 = icmp ult i64 %src, %offs
  %c2 = icmp ult i64 %src, %offs4
  %or.cond = or i1 %c1, %c2
  br i1 %or.cond, label %trap, label %cont

trap:
  ret i1 true

cont:
  ; If %i is undef, its reads in %offs and here can differ.
  %offs.re = add i64 8, %i
  %g = icmp ult i64 %src, %offs.re
; CHECK: ret i1 %g
  ret i1 %g
}
