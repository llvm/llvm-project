; RUN: llvm-ml64 -filetype=s %s /Fo - | FileCheck %s

; A text macro can end with a structure type and a dot, leaving the field name
; to follow it in the source, as in LZMA SDK's LzmaDecOpt.asm.

S struct
  a dq ?
  b dd ?
S ends

LOC textequ <[rax].S.>

.code

f proc
  mov LOC b, ecx
; CHECK: mov dword ptr [rax + 8], ecx
  mov rdx, LOC a
; CHECK: mov rdx, qword ptr [rax]
  mov ecx, LOC b
; CHECK: mov ecx, dword ptr [rax + 8]
  ret
f endp

end
