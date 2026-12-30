; REQUIRES: aarch64
;; A function that needs DWARF unwind info must keep its FDE when LTO defines
;; it with a global symbol. Symbols that LTO defines report their bitcode file
;; as getFile() (for the map file), while their FDE lives in the object file
;; that LTO emitted.

; RUN: rm -rf %t; split-file %s %t
; RUN: llc -filetype=obj %t/ext.ll -o %t/ext.o
; RUN: opt -module-summary %t/lib.ll -o %t/lib.thin.o
; RUN: opt -module-summary %t/main.ll -o %t/main.thin.o
; RUN: %lld -arch arm64 -lSystem %t/lib.thin.o %t/main.thin.o %t/ext.o -o %t/thin
; RUN: llvm-objdump --macho --syms --unwind-info %t/thin > %t/thin.txt
; RUN: llvm-dwarfdump --eh-frame %t/thin >> %t/thin.txt
; RUN: FileCheck %s < %t/thin.txt

;; Full LTO internalizes f1 and f2, but main stays global.
; RUN: opt %t/lib.ll -o %t/lib.full.o
; RUN: opt %t/main.ll -o %t/main.full.o
; RUN: %lld -arch arm64 -lSystem %t/lib.full.o %t/main.full.o %t/ext.o -o %t/full
; RUN: llvm-objdump --macho --syms --unwind-info %t/full > %t/full.txt
; RUN: llvm-dwarfdump --eh-frame %t/full >> %t/full.txt
; RUN: FileCheck %s --check-prefix=FULL < %t/full.txt

; CHECK-LABEL: SYMBOL TABLE:
; CHECK-DAG:   [[#%x,F1:]]   l F __TEXT,__text .hidden _f1
; CHECK-DAG:   [[#%x,F2:]]   l F __TEXT,__text .hidden _f2
; CHECK-DAG:   [[#%x,MAIN:]] g F __TEXT,__text _main
; CHECK-LABEL: Second level indices:
; CHECK-DAG:   function offset=0x[[#%.8x,F1 - 0x100000000]], encoding[{{[0-9]+}}]=0x03{{[0-9a-f]+}}
; CHECK-DAG:   function offset=0x[[#%.8x,F2 - 0x100000000]], encoding[{{[0-9]+}}]=0x03{{[0-9a-f]+}}
; CHECK-DAG:   function offset=0x[[#%.8x,MAIN - 0x100000000]], encoding[{{[0-9]+}}]=0x03{{[0-9a-f]+}}
; CHECK-LABEL: .eh_frame contents:
; CHECK-DAG:   FDE cie={{[0-9a-f]+}} pc=[[#%x,F1]]...
; CHECK-DAG:   FDE cie={{[0-9a-f]+}} pc=[[#%x,F2]]...
; CHECK-DAG:   FDE cie={{[0-9a-f]+}} pc=[[#%x,MAIN]]...

; FULL-LABEL: SYMBOL TABLE:
; FULL:       [[#%x,MAIN:]] g F __TEXT,__text _main
; FULL-LABEL: Second level indices:
; FULL:       function offset=0x[[#%.8x,MAIN - 0x100000000]], encoding[{{[0-9]+}}]=0x03{{[0-9a-f]+}}
; FULL-LABEL: .eh_frame contents:
; FULL:       FDE cie={{[0-9a-f]+}} pc=[[#%x,MAIN]]...

;--- lib.ll
target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128-Fn32"
target triple = "arm64-apple-macosx11.0.0"

declare i32 @g(i32)

;; Without a frame pointer, saving only the link register needs DWARF unwind
;; info: compact unwind cannot describe it.
define hidden i32 @first(i32 %x) noinline uwtable "frame-pointer"="none" {
  %a = call i32 @g(i32 %x)
  %b = call i32 @g(i32 %a)
  %c = add i32 %b, 1
  ret i32 %c
}

define hidden i32 @f1(i32 %x) noinline uwtable "frame-pointer"="none" {
  %a = call i32 @g(i32 %x)
  %b = call i32 @g(i32 %a)
  %c = add i32 %b, 2
  ret i32 %c
}

define hidden i32 @f2(i32 %x) noinline uwtable "frame-pointer"="none" {
  %a = call i32 @g(i32 %x)
  %b = call i32 @g(i32 %a)
  %c = add i32 %b, 3
  ret i32 %c
}

;--- main.ll
target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128-Fn32"
target triple = "arm64-apple-macosx11.0.0"

declare i32 @first(i32)
declare i32 @f1(i32)
declare i32 @f2(i32)

define i32 @main(i32 %x, ptr %argv) noinline uwtable "frame-pointer"="none" {
  %a = call i32 @first(i32 %x)
  %b = call i32 @f1(i32 %a)
  %c = call i32 @f2(i32 %b)
  %d = add i32 %c, 4
  ret i32 %d
}

;--- ext.ll
target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128-Fn32"
target triple = "arm64-apple-macosx11.0.0"

@sink = global i32 0

define i32 @g(i32 %x) noinline {
  %v = load volatile i32, ptr @sink
  %r = add i32 %v, %x
  ret i32 %r
}
