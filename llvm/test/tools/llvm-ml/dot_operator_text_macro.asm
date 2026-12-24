; RUN: llvm-ml64 -filetype=s %s /Fo - | FileCheck %s

; A text macro can end with a structure type and a dot, leaving the field name
; to follow it in the source, as in LZMA SDK's LzmaDecOpt.asm.

I struct
  p dd ?
  x dd ?
I ends

S struct
  a dq ?
  b dd ?
  n I <>
S ends

LOC textequ <[rax].S.>
LOCN textequ <[rax].S.n.>

.code

f proc
  mov LOC b, ecx
; CHECK: mov dword ptr [rax + 8], ecx
  mov rdx, LOC a
; CHECK: mov rdx, qword ptr [rax]
  mov ecx, LOC b
; CHECK: mov ecx, dword ptr [rax + 8]
  mov ecx, LOC n.x
; CHECK: mov ecx, dword ptr [rax + 16]
  mov LOC n.x, ecx
; CHECK: mov dword ptr [rax + 16], ecx
  mov ecx, LOCN x
; CHECK: mov ecx, dword ptr [rax + 16]
  ret
f endp

end