; RUN: llc < %s -mtriple=thumb-apple-darwin -frame-pointer=all | FileCheck %s
; RUN: llc < %s -mtriple=thumb-linux-gnueabi -frame-pointer=all | FileCheck %s

; CHECK-LABEL: {{^_?}}f:
; CHECK-NOT: r11
define i32 @f() {
entry:
	ret i32 10
}
