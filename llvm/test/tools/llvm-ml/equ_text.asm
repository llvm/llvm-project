; RUN: llvm-ml64 -filetype=s %s /Fo - | FileCheck %s

; EQU defines a text macro when its value is not a constant expression.

ElementPtr EQU DWORD PTR
movupf EQU movups
ElementSize EQU (1 SHL 2)
QwordField EQU dq ?
ptr_equ TEXTEQU <EQU DWORD>
ExpandedPtr ptr_equ PTR

S struct
  a QwordField
  b QwordField
S ends
struct_operand EQU [rcx].S.

; A non-constant value is kept as written, so a text macro in it is expanded
; when the EQU is used, not when it is defined.
reg EQU rdx
reg_plus_one EQU reg + 1
reg_plus_four EQU reg + \
  4
reg_plus_eight EQU reg + \ ; the comment does not end the logical line
  8
one_plus_reg EQU 1 + reg ; comment
equ_keyword TEXTEQU <EQU>
reg_plus_twelve equ_keyword reg + 12
reg TEXTEQU <rcx>

.code
t1 PROC
  mov eax, ElementPtr [rcx]
  movupf xmm0, XMMWORD PTR [rcx]
  mov eax, ElementSize
  mov rax, struct_operand b
  mov rax, [reg_plus_one]
  mov rax, [one_plus_reg]
  mov rax, [reg_plus_four]
  mov rax, [reg_plus_eight]
  mov rax, [reg_plus_twelve]
  mov edx, ExpandedPtr [rcx]
  ret
t1 ENDP

; CHECK-LABEL: t1:
; CHECK-NEXT: mov eax, dword ptr [rcx]
; CHECK-NEXT: movups xmm0, xmmword ptr [rcx]
; CHECK-NEXT: mov eax, 4
; CHECK-NEXT: mov rax, qword ptr [rcx + 8]
; CHECK-NEXT: mov rax, qword ptr [rcx + 1]
; CHECK-NEXT: mov rax, qword ptr [rcx + 1]
; CHECK-NEXT: mov rax, qword ptr [rcx + 4]
; CHECK-NEXT: mov rax, qword ptr [rcx + 8]
; CHECK-NEXT: mov rax, qword ptr [rcx + 12]
; CHECK-NEXT: mov edx, dword ptr [rcx]
; CHECK-NEXT: ret

END
