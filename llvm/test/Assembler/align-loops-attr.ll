; RUN: llvm-as < %s | llvm-dis | FileCheck %s

; CHECK: define void @align1() [[ALIGN1:#[0-9]+]]
define void @align1() "align-loops"="1" {
  ret void
}

; CHECK: define void @align32() [[ALIGN32:#[0-9]+]]
define void @align32() "align-loops"="32" {
  ret void
}

; CHECK: define void @max() [[MAX:#[0-9]+]]
define void @max() "align-loops"="4294967296" {
  ret void
}

; CHECK: attributes [[ALIGN1]] = { "align-loops"="1" }
; CHECK: attributes [[ALIGN32]] = { "align-loops"="32" }
; CHECK: attributes [[MAX]] = { "align-loops"="4294967296" }
