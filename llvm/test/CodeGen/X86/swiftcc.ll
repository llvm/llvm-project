; RUN: llc -mtriple x86_64-- -filetype asm -o - %s | FileCheck %s
; RUN: llc -mtriple x86_64-unknown-windows-msvc -filetype asm -o - %s | FileCheck %s --check-prefix=MSVC

define swiftcc void @f() {
  %1 = alloca i8
  ret void
}

; MSVC-LABEL: f
; MSVC: .seh_stackalloc 8
; MSVC: .seh_endprologue

declare swiftcc i64 @myFunc()
define swiftcc i64 @myFunc2()  nounwind {
  %r = tail call swiftcc i64 @myFunc()
  ret i64 %r
}

; CHECK-LABEL: myFunc2
; CHECK: jmp myFunc
; CHECK-NOT: call

declare swiftcc { i128, i128 } @callee(i128, i128)

; The C calling convention cannot assign all four i64 result pieces.
define i128 @forward_first(i128 %a, i128 %b) {
; CHECK-LABEL: forward_first:
; CHECK:       callq callee
; CHECK:       retq
  %r = tail call swiftcc { i128, i128 } @callee(i128 %a, i128 %b)
  %q = extractvalue { i128, i128 } %r, 0
  ret i128 %q
}

declare swiftcc i128 @callee_i128(i128)

; Both calling conventions return an i128 in RAX and RDX.
define i128 @forward_i128(i128 %a) {
; CHECK-LABEL: forward_i128:
; CHECK:       jmp callee_i128
  %r = tail call swiftcc i128 @callee_i128(i128 %a)
  ret i128 %r
}
