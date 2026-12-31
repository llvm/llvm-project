; RUN: llc -mtriple=hexagon < %s | FileCheck %s --check-prefixes=CHECK,LLC
; RUN: opt -passes=instcombine -S < %s | llc -mtriple=hexagon | FileCheck %s --check-prefixes=CHECK

; 1 << cttz(~x) is canonicalized by InstCombine to (x + 1) & ~x. Make sure
; that form (and the equivalent y & -y with y = ~x) is selected as ct1 + lsl
; rather than add + xor + and with a -1 in a register. The second RUN line
; checks the whole path from the original cttz form.

; CHECK-LABEL: lowest_clear_bit:
; CHECK-NOT:   xor
; CHECK:       [[R:r[0-9]+]] = ct1(r0)
; CHECK-NEXT:  }
; CHECK-NEXT:  {
; CHECK-NEXT:  r0 = lsl(#1,[[R]])
; CHECK-NOT:   xor
define i32 @lowest_clear_bit(i32 %x) {
  %inc = add i32 %x, 1
  %not = xor i32 %x, -1
  %r = and i32 %inc, %not
  ret i32 %r
}

; Operands of the 'and' commuted.
; CHECK-LABEL: lowest_clear_bit_commuted:
; CHECK-NOT:   xor
; CHECK:       [[R:r[0-9]+]] = ct1(r0)
; CHECK:       r0 = lsl(#1,[[R]])
; CHECK-NOT:   xor
define i32 @lowest_clear_bit_commuted(i32 %x) {
  %inc = add i32 %x, 1
  %not = xor i32 %x, -1
  %r = and i32 %not, %inc
  ret i32 %r
}

; y & -y with y = ~x.
; CHECK-LABEL: lowest_set_bit_of_not:
; CHECK-NOT:   sub
; CHECK:       [[R:r[0-9]+]] = ct1(r0)
; CHECK:       r0 = lsl(#1,[[R]])
define i32 @lowest_set_bit_of_not(i32 %x) {
  %y = xor i32 %x, -1
  %ny = sub i32 0, %y
  %r = and i32 %y, %ny
  ret i32 %r
}

; The original form.
; CHECK-LABEL: ctz_not_shift:
; CHECK:       [[R:r[0-9]+]] = ct1(r0)
; CHECK:       r0 = lsl(#1,[[R]])
; CHECK-NOT:   xor
define i32 @ctz_not_shift(i32 %x) {
  %not = xor i32 %x, -1
  %c = call i32 @llvm.cttz.i32(i32 %not, i1 true)
  %r = shl i32 1, %c
  ret i32 %r
}

; If x + 1 has another user the add stays live, so ct1 + lsl would be larger.
; CHECK-LABEL: multi_use_add:
; CHECK-NOT:   ct1
; CHECK:       add(r0,#1)
; CHECK:       {{(and|xor)}}(
define i32 @multi_use_add(i32 %x, ptr %p) {
  %inc = add i32 %x, 1
  store i32 %inc, ptr %p
  %not = xor i32 %x, -1
  %r = and i32 %inc, %not
  ret i32 %r
}

; Same when ~x has another user.
; CHECK-LABEL: multi_use_not:
; CHECK-NOT:   ct1
; CHECK:       add(r0,#1)
; CHECK:       {{(and|xor)}}(
define i32 @multi_use_not(i32 %x, ptr %p) {
  %inc = add i32 %x, 1
  %not = xor i32 %x, -1
  store i32 %not, ptr %p
  %r = and i32 %inc, %not
  ret i32 %r
}

; Same for the y & -y form when -y has another user. (InstCombine rewrites this
; into the first form, so the sub is only checked without it.)
; CHECK-LABEL: multi_use_neg:
; CHECK-NOT:   ct1
; LLC:         sub(#0,
define i32 @multi_use_neg(i32 %x, ptr %p) {
  %y = xor i32 %x, -1
  %ny = sub i32 0, %y
  store i32 %ny, ptr %p
  %r = and i32 %y, %ny
  ret i32 %r
}

; If y = ~x has another user, selecting ct1 + lsl requires an extra copy.
; CHECK-LABEL: multi_use_y:
; CHECK-NOT:   ct1
; LLC:         sub(#-1,
; LLC:         sub(#0,
; LLC:         and(
define i32 @multi_use_y(i32 %x, ptr %p) {
  %y = xor i32 %x, -1
  store i32 %y, ptr %p
  %ny = sub i32 0, %y
  %r = and i32 %y, %ny
  ret i32 %r
}

declare i32 @llvm.cttz.i32(i32, i1)
