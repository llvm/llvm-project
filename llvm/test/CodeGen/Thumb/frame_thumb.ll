; RUN: llc < %s -mtriple=thumb-apple-darwin -frame-pointer=all | FileCheck --check-prefix=DARWIN %s
; RUN: llc < %s -mtriple=thumb-linux-gnueabi -frame-pointer=all | FileCheck --check-prefix=LINUX %s

; The frame pointer should be r7. Thumb1 code should not use r11.

; DARWIN-LABEL: _f:
; DARWIN:      push {r7, lr}
; DARWIN-NEXT: add r7, sp, #0
; DARWIN-NEXT: movs r0, #10
; DARWIN-NEXT: pop {r7}
; DARWIN-NEXT: pop {r1}
; DARWIN-NEXT: bx r1

; LINUX-LABEL: f:
; LINUX:      .save {r7, lr}
; LINUX-NEXT: push {r7, lr}
; LINUX-NEXT: .setfp r7, sp
; LINUX-NEXT: add r7, sp, #0
; LINUX-NEXT: movs r0, #10
; LINUX-NEXT: pop {r7}
; LINUX-NEXT: pop {r1}
; LINUX-NEXT: bx r1
define i32 @f() {
entry:
	ret i32 10
}
