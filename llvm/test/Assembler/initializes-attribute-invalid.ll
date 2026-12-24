; RUN: split-file %s %t
; RUN: not llvm-as < %s %t/outer_left_parenthesis.ll -disable-output 2>&1 | FileCheck %s --check-prefix=OUTER-LEFT
; RUN: not llvm-as < %s %t/inner_left_parenthesis.ll -disable-output 2>&1 | FileCheck %s --check-prefix=INNER-LEFT
; RUN: not llvm-as < %s %t/inner_right_parenthesis.ll -disable-output 2>&1 | FileCheck %s --check-prefix=INNER-RIGHT
; RUN: not llvm-as < %s %t/outer_right_parenthesis.ll -disable-output 2>&1 | FileCheck %s --check-prefix=OUTER-RIGHT
; RUN: not llvm-as < %s %t/integer.ll -disable-output 2>&1 | FileCheck %s --check-prefix=INTEGER
; RUN: not llvm-as < %s %t/lower_equal_upper.ll -disable-output 2>&1 | FileCheck %s --check-prefix=LOWER-EQUAL-UPPER
; RUN: not llvm-as < %s %t/inner_comma.ll -disable-output 2>&1 | FileCheck %s --check-prefix=INNER-COMMA
; RUN: not llvm-as < %s %t/outer_comma.ll -disable-output 2>&1 | FileCheck %s --check-prefix=OUTER-COMMA
; RUN: not llvm-as < %s %t/empty1.ll -disable-output 2>&1 | FileCheck %s --check-prefix=EMPTY1
; RUN: not llvm-as < %s %t/empty2.ll -disable-output 2>&1 | FileCheck %s --check-prefix=EMPTY2
; RUN: not llvm-as %t/too_wide_upper.ll -disable-output 2>&1 | FileCheck %s --check-prefix=TOO-WIDE-UPPER
; RUN: not llvm-as %t/too_wide_lower.ll -disable-output 2>&1 | FileCheck %s --check-prefix=TOO-WIDE-LOWER
; RUN: not llvm-as %t/too_wide_hex_unsigned.ll -disable-output 2>&1 | FileCheck %s --check-prefix=TOO-WIDE-HEX-UNSIGNED
; RUN: not llvm-as %t/too_wide_hex_signed.ll -disable-output 2>&1 | FileCheck %s --check-prefix=TOO-WIDE-HEX-SIGNED
; RUN: not llvm-as %t/too_wide_hex_zero.ll -disable-output 2>&1 | FileCheck %s --check-prefix=TOO-WIDE-HEX-ZERO

;--- outer_left_parenthesis.ll
; OUTER-LEFT: expected '('
define void @foo(ptr initializes 0, 4 %a) {
  ret void
}

;--- inner_left_parenthesis.ll
; INNER-LEFT: expected '('
define void @foo(ptr initializes(0, 4 %a) {
  ret void
}

;--- inner_right_parenthesis.ll
; INNER-RIGHT: expected ')'
define void @foo(ptr initializes((0, 4 %a) {
  ret void
}

;--- outer_right_parenthesis.ll
; OUTER-RIGHT: expected ')'
define void @foo(ptr initializes((0, 4) %a) {
  ret void
}

;--- integer.ll
; INTEGER: expected integer
define void @foo(ptr initializes((0.5, 4)) %a) {
  ret void
}

;--- lower_equal_upper.ll
; LOWER-EQUAL-UPPER: the range should not represent the full or empty set!
define void @foo(ptr initializes((4, 4)) %a) {
  ret void
}

;--- inner_comma.ll
; INNER-COMMA: expected ','
define void @foo(ptr initializes((0 4)) %a) {
  ret void
}

;--- outer_comma.ll
; OUTER-COMMA: expected ')'
define void @foo(ptr initializes((0, 4) (8, 12)) %a) {
  ret void
}

;--- empty1.ll
; EMPTY1: expected '('
define void @foo(ptr initializes() %a) {
  ret void
}

;--- empty2.ll
; EMPTY2: expected integer
define void @foo(ptr initializes(()) %a) {
  ret void
}

;--- too_wide_upper.ll
; TOO-WIDE-UPPER: integer is too large for 64 bits
define void @foo(ptr initializes((0, 18446744073709551616)) %a) {
  ret void
}

;--- too_wide_lower.ll
; TOO-WIDE-LOWER: integer is too large for 64 bits
define void @foo(ptr initializes((-9223372036854775809, 8)) %a) {
  ret void
}

;--- too_wide_hex_unsigned.ll
; TOO-WIDE-HEX-UNSIGNED: integer is too large for 64 bits
define void @foo(ptr initializes((0, u0x10000000000000000)) %a) {
  ret void
}

;--- too_wide_hex_signed.ll
; TOO-WIDE-HEX-SIGNED: integer is too large for 64 bits
define void @foo(ptr initializes((s0x1FFFFFFFFFFFFFFFF, 0)) %a) {
  ret void
}

;--- too_wide_hex_zero.ll
; TOO-WIDE-HEX-ZERO: integer is too large for 64 bits
define void @foo(ptr initializes((u0x00000000000000000, 8)) %a) {
  ret void
}
