; RUN: not llvm-as -disable-output < %s 2>&1 | FileCheck %s

; CHECK: "align-loops" must be a power of two: 0
define void @zero() "align-loops"="0" {
  ret void
}

; CHECK: "align-loops" must be a power of two: 24
define void @not_pow2() "align-loops"="24" {
  ret void
}

; CHECK: "align-loops" must be a power of two: abc
define void @not_int() "align-loops"="abc" {
  ret void
}

; CHECK: "align-loops" is larger than the implementation defined limit: 8589934592
define void @above_max() "align-loops"="8589934592" {
  ret void
}

; CHECK: "align-loops" must be a power of two: 18446744073709551616
define void @overflow() "align-loops"="18446744073709551616" {
  ret void
}
