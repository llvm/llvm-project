; RUN: llvm-ml64 -filetype=s %s /Fo - | FileCheck %s

; Like ml64, COMMENT's delimiter is the first non-blank character after the
; directive. The comment ends at the next occurrence of that character, on
; the same line or a later line. The rest of that line is ignored.

.code
f proc

COMMENT @
  mov eax, 1
@
  mov eax, 2

COMMENT @ the comment ends here @ mov eax, 3
  mov eax, 4

COMMENT qrs
  mov ebx, 5
  this line contains the delimiter q, so the comment ends here
  mov eax, 7

COMMENT ~
  mov eax, 8
end ~ mov eax, 9
  mov eax, 10

; The delimiter is found even after a ';', and the text in between need not
; be valid tokens.
COMMENT @ text ; @ mov eax, 11
  mov eax, 12

COMMENT ^
  mov eax, 13
  ; the comment ends here ^ mov eax, 14
  mov eax, 15

COMMENT !
  don't stop here
!
  mov eax, 16

  ret
f endp

; CHECK-LABEL: f:
; CHECK-NOT: mov
; CHECK: mov eax, 2
; CHECK-NOT: mov
; CHECK: mov eax, 4
; CHECK-NOT: mov
; CHECK: mov eax, 7
; CHECK-NOT: mov
; CHECK: mov eax, 10
; CHECK-NOT: mov
; CHECK: mov eax, 12
; CHECK-NOT: mov
; CHECK: mov eax, 15
; CHECK-NOT: mov
; CHECK: mov eax, 16
; CHECK-NOT: mov
; CHECK: ret

end
