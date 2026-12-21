; RUN: llvm-ml -filetype=s %s /Fo - | FileCheck %s

.code

; The delimiter can be followed by text on the same line.
; Everything until after the next line containing the delimiter is ignored
; (ignoring text after the delimiter on that line).
comment ~ mov eax, 1
  mov eax, 2
  mov eax, 3 ~ mov eax, 4

t1:
  ret

; CHECK-LABEL: t1:
; CHECK-NOT: mov
; CHECK: ret

; The delimiter can also be the last thing on its line.
comment @
  mov eax, 5
@

t2:
  ret

; CHECK-LABEL: t2:
; CHECK-NOT: mov
; CHECK: ret

end
