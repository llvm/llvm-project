; RUN: llc < %s -mtriple=thumbv7-apple-darwin -frame-pointer=none | FileCheck %s
; RUN: llc < %s -mtriple=thumbv7-linux -frame-pointer=none | FileCheck %s

; CHECK-LABEL: {{^_?}}t:
; CHECK-NOT: mov
define void @t() nounwind readnone {
  ret void
}
