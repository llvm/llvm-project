; RUN: opt -S -mtriple=x86_64-- \
; RUN:   -passes='require<libcall-lowering-info>,expand-ir-insts,simplifycfg,instcombine' \
; RUN:   < %s | FileCheck %s

; Value-level tests for uitofp/sitofp of an integer wider than the target
; supports to half. The result is assembled directly in half precision, so its
; 5-bit exponent must round and overflow on its own rather than through float.
; instcombine folds the expansion so the half result can be checked through its
; bit pattern.

define i32 @ui129_one() {
; CHECK-LABEL: define i32 @ui129_one(
; CHECK:       ret i32 15360
  %r = uitofp i129 1 to half
  %bits = bitcast half %r to i16
  %result = zext i16 %bits to i32
  ret i32 %result
}

define i32 @si129_minus_one() {
; CHECK-LABEL: define i32 @si129_minus_one(
; CHECK:       ret i32 48128
  %r = sitofp i129 -1 to half
  %bits = bitcast half %r to i16
  %result = zext i16 %bits to i32
  ret i32 %result
}

; 2049 is a tie between 2048 and 2050 and rounds to the even 2048.
define i32 @ui129_tie_rounds_down_to_even() {
; CHECK-LABEL: define i32 @ui129_tie_rounds_down_to_even(
; CHECK:       ret i32 26624
  %r = uitofp i129 2049 to half
  %bits = bitcast half %r to i16
  %result = zext i16 %bits to i32
  ret i32 %result
}

; 2051 is a tie between 2050 and 2052 and rounds to the even 2052.
define i32 @ui129_tie_rounds_up_to_even() {
; CHECK-LABEL: define i32 @ui129_tie_rounds_up_to_even(
; CHECK:       ret i32 26626
  %r = uitofp i129 2051 to half
  %bits = bitcast half %r to i16
  %result = zext i16 %bits to i32
  ret i32 %result
}

; 4099 is 1 above the midpoint between 4096 and 4100, so the sticky bit must
; round it up.
define i32 @ui129_sticky_rounds_up() {
; CHECK-LABEL: define i32 @ui129_sticky_rounds_up(
; CHECK:       ret i32 27649
  %r = uitofp i129 4099 to half
  %bits = bitcast half %r to i16
  %result = zext i16 %bits to i32
  ret i32 %result
}

; The largest finite half is exact.
define i32 @ui129_max_finite() {
; CHECK-LABEL: define i32 @ui129_max_finite(
; CHECK:       ret i32 31743
  %r = uitofp i129 65504 to half
  %bits = bitcast half %r to i16
  %result = zext i16 %bits to i32
  ret i32 %result
}

; Just below the midpoint between 65504 and 2^16 still rounds to 65504.
define i32 @ui129_below_overflow_midpoint() {
; CHECK-LABEL: define i32 @ui129_below_overflow_midpoint(
; CHECK:       ret i32 31743
  %r = uitofp i129 65519 to half
  %bits = bitcast half %r to i16
  %result = zext i16 %bits to i32
  ret i32 %result
}

; 65520 is the midpoint between 65504 (odd significand) and 2^16, so it rounds
; up into the exponent and gives infinity.
define i32 @ui129_rounds_to_inf() {
; CHECK-LABEL: define i32 @ui129_rounds_to_inf(
; CHECK:       ret i32 31744
  %r = uitofp i129 65520 to half
  %bits = bitcast half %r to i16
  %result = zext i16 %bits to i32
  ret i32 %result
}

define i32 @si129_rounds_to_neg_inf() {
; CHECK-LABEL: define i32 @si129_rounds_to_neg_inf(
; CHECK:       ret i32 64512
  %r = sitofp i129 -65520 to half
  %bits = bitcast half %r to i16
  %result = zext i16 %bits to i32
  ret i32 %result
}

; 2^16 is out of range before rounding and saturates to infinity.
define i32 @ui129_overflow() {
; CHECK-LABEL: define i32 @ui129_overflow(
; CHECK:       ret i32 31744
  %r = uitofp i129 65536 to half
  %bits = bitcast half %r to i16
  %result = zext i16 %bits to i32
  ret i32 %result
}

define i32 @ui129_max() {
; CHECK-LABEL: define i32 @ui129_max(
; CHECK:       ret i32 31744
  %r = uitofp i129 680564733841876926926749214863536422911 to half
  %bits = bitcast half %r to i16
  %result = zext i16 %bits to i32
  ret i32 %result
}
