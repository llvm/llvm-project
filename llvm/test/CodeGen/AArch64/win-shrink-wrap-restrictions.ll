; RUN: llc -mtriple=aarch64-pc-windows-msvc -enable-shrink-wrap=true \
; RUN:   -verify-machineinstrs %s -o - | FileCheck %s --check-prefixes=ASM,POP
; RUN: llc -mtriple=aarch64-pc-windows-msvc -enable-shrink-wrap=true \
; RUN:   -verify-machineinstrs -filetype=obj %s -o %t.obj
; RUN: llvm-readobj --unwind %t.obj | FileCheck %s --check-prefix=UNWIND
; RUN: llc -mtriple=aarch64-unknown-linux-gnu -verify-machineinstrs %s -o - \
; RUN:   | FileCheck %s --check-prefix=POP
; RUN: llc -mtriple=aarch64-unknown-linux-gnu -enable-shrink-wrap=true \
; RUN:   -verify-machineinstrs %s -o - | FileCheck %s --check-prefix=POP

; Forcing shrink wrapping must still honor Windows CFI placement restrictions.
; A supported function moves its frame off the early-return path, whereas a
; personality or signed return address requires an entry frame.
define i32 @supported(i1 %skip) uwtable {
; ASM-LABEL: supported:
; ASM-NOT: .seh_proc
; ASM: tbz w0, #0,
; ASM: .seh_proc supported
; ASM: .seh_endprologue
; ASM: bl work
; UNWIND: Function: supported +0xC (0xC)
entry:
  br i1 %skip, label %return, label %slow

slow:
  %called = call i32 @work(ptr null)
  %result = add i32 %called, 1
  br label %return

return:
  %value = phi i32 [ 0, %entry ], [ %result, %slow ]
  ret i32 %value
}

define i32 @with_personality(i1 %skip) uwtable personality ptr @__C_specific_handler {
; ASM-LABEL: with_personality:
; ASM: .seh_proc with_personality
; ASM-NOT: tbz
; ASM: .seh_endprologue
; ASM: tbz
; ASM: bl work
; UNWIND: Function: with_personality (
entry:
  br i1 %skip, label %return, label %slow

slow:
  %called = call i32 @work(ptr null)
  %result = add i32 %called, 1
  br label %return

return:
  %value = phi i32 [ 0, %entry ], [ %result, %slow ]
  ret i32 %value
}

define i32 @signed_return(i1 %skip) uwtable "sign-return-address"="non-leaf" "sign-return-address-key"="b_key" {
; ASM-LABEL: signed_return:
; ASM: .seh_proc signed_return
; ASM-NOT: tbz
; ASM: .seh_pac_sign_lr
; ASM: .seh_endprologue
; ASM: tbz
; ASM: bl work
; UNWIND: Function: signed_return (
; UNWIND: 0xfc                ; pacibsp
entry:
  br i1 %skip, label %return, label %slow

slow:
  %called = call i32 @work(ptr null)
  %result = add i32 %called, 1
  br label %return

return:
  %value = phi i32 [ 0, %entry ], [ %result, %slow ]
  ret i32 %value
}

; Even the early return must pop the incoming stack arguments.
define swifttailcc i32 @callee_pop(i1 %skip, i64 %a1, i64 %a2, i64 %a3,
                                  i64 %a4, i64 %a5, i64 %a6, i64 %a7,
                                  i64 %a8, i64 %a9) uwtable {
; POP-LABEL: callee_pop:
; POP-NOT: tbz
; POP: str x30, [sp, #-16]!
; POP: tbz w0, #0,
; POP-NOT: {{^[ \t]+}}ret
; POP: ldr x30, [sp], #16
; POP-NOT: {{^[ \t]+}}ret
; POP: add sp, sp, #16
; POP: ret
; UNWIND: Function: callee_pop (
entry:
  br i1 %skip, label %early, label %slow

slow:
  %r = call i32 @work(ptr null)
  %v = add i32 %r, 1
  ret i32 %v

early:
  ret i32 0
}

declare i32 @work(ptr)
declare i32 @__C_specific_handler(...)
