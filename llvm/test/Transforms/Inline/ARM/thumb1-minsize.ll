; RUN: opt -passes=inline -mtriple=thumbv6m-none-eabi -S < %s | FileCheck %s --check-prefixes=CHECK,THUMB1
; RUN: opt -passes=inline -mtriple=thumbv5-none-eabi -S < %s | FileCheck %s --check-prefixes=CHECK,DEFAULT
; RUN: opt -passes=inline -mtriple=thumbv7m-none-eabi -S < %s | FileCheck %s --check-prefixes=CHECK,DEFAULT
; RUN: opt -passes=inline -mtriple=thumbv6m-none-eabi -mattr=+long-calls -S < %s | FileCheck %s --check-prefixes=CHECK,DEFAULT

define i32 @adjust(i32 %x) {
  %a = add i32 %x, 17
  %b = lshr i32 %a, 5
  %c = xor i32 %a, %b
  %d = mul i32 %c, 17
  ret i32 %d
}

; At -Oz a direct Thumb-1 call is cheaper than duplicating the arithmetic.
; CHECK-LABEL: define i32 @shared(
; THUMB1-COUNT-4: call i32 @adjust(
; DEFAULT-NOT: call
; CHECK: ret i32
define i32 @shared(i32 %x) minsize optsize {
  %a = call i32 @adjust(i32 %x)
  %b = call i32 @adjust(i32 %a)
  %c = call i32 @adjust(i32 %b)
  %d = call i32 @adjust(i32 %c)
  ret i32 %d
}

; Constant folding still makes this call profitable to inline.
; CHECK-LABEL: define i32 @folded(
; CHECK-NOT: call
; CHECK: ret i32
define i32 @folded() minsize optsize {
  %r = call i32 @adjust(i32 1)
  ret i32 %r
}

; CHECK-LABEL: define i32 @speed(
; CHECK-NOT: call
; CHECK: ret i32
define i32 @speed(i32 %x) {
  %r = call i32 @adjust(i32 %x)
  ret i32 %r
}

define internal i32 @few_uses(i32 %x) {
  %a = xor i32 %x, 7
  %b = shl i32 %a, 2
  %c = add i32 %a, %b
  %d = lshr i32 %c, 5
  ret i32 %d
}

; With just three calls, inlining can eliminate the helper entirely.
; CHECK-LABEL: define i32 @small(
; CHECK-NOT: call
; CHECK: ret i32
define i32 @small(i32 %x) minsize optsize {
  %a = call i32 @few_uses(i32 %x)
  %b = call i32 @few_uses(i32 %a)
  %c = call i32 @few_uses(i32 %b)
  ret i32 %c
}

; A constant argument eliminates a branch and the fallback call.
declare i32 @fallback(i32)

define i32 @conditional(i32 %x, i1 %fast) {
  br i1 %fast, label %yes, label %no
yes:
  %a = add i32 %x, 17
  %b = lshr i32 %a, 5
  %c = xor i32 %a, %b
  %d = mul i32 %c, 17
  %e = xor i32 %d, 9
  ret i32 %e
no:
  %r = call i32 @fallback(i32 %x)
  ret i32 %r
}

; CHECK-LABEL: define i32 @specialize(
; CHECK-NOT: call i32 @conditional
; CHECK: ret i32
define i32 @specialize(i32 %x) minsize optsize {
  %a = call i32 @conditional(i32 %x, i1 true)
  %b = call i32 @conditional(i32 %a, i1 true)
  %c = call i32 @conditional(i32 %b, i1 true)
  %d = call i32 @conditional(i32 %c, i1 true)
  ret i32 %d
}
