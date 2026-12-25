; REQUIRES: x86
; RUN: rm -rf %t.dir && split-file %s %t.dir

;; A lazy bitcode file can be the first input to mention a symbol name, and the
;; name can live in memory that the lto::InputFile owns: if the file has no
;; usable symbol table, the reader builds one. The InputFile is destroyed when
;; LTO takes the file, so the linker has to keep its own copy of the name.
;; Otherwise the definition in the object that LTO generates is not matched
;; with the symbol, and the reference from main.obj stays undefined.

;; llvm-as has no asm parser, so it writes no symbol table for a module with
;; module-level inline asm.
; RUN: llvm-as %t.dir/lazy.ll -o %t.dir/lazy.bc
; RUN: llvm-bcanalyzer -dump %t.dir/lazy.bc | \
; RUN:     FileCheck %s --implicit-check-not=SYMTAB_BLOCK
; CHECK: <MODULE_BLOCK

; RUN: llc -filetype=obj %t.dir/main.ll -o %t.dir/main.obj
; RUN: lld-link -out:%t.dir/a.exe -entry:main -subsystem:console \
; RUN:     -start-lib %t.dir/lazy.bc -end-lib %t.dir/main.obj

#--- lazy.ll
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"

module asm ".text"

define i32 @a_function_with_a_long_name() {
  ret i32 42
}

#--- main.ll
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"

declare i32 @a_function_with_a_long_name()

define i32 @main() {
  %r = call i32 @a_function_with_a_long_name()
  ret i32 %r
}
