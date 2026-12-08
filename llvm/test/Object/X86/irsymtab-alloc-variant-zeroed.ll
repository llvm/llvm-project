;; Tests that "alloc-variant-zeroed" targets on functions are surfaced as
;; undefined, non-used symbols in ModuleSymbolTable and IRSymtab (including
;; through the lazy bitcode upgrade path and with target mangling).

; RUN: split-file %s %t
; RUN: env LLVM_OVERRIDE_PRODUCER=producer opt -o %t/elf.bc %t/elf.ll
; RUN: env LLVM_OVERRIDE_PRODUCER=producer llvm-lto2 dump-symtab %t/elf.bc | FileCheck --check-prefix=ELF %s
; RUN: env LLVM_OVERRIDE_PRODUCER=consumer llvm-lto2 dump-symtab %t/elf.bc | FileCheck --check-prefix=ELF %s
; RUN: llvm-nm %t/elf.bc | FileCheck --check-prefix=ELF-NM %s

; RUN: env LLVM_OVERRIDE_PRODUCER=producer opt -o %t/macho.bc %t/macho.ll
; RUN: env LLVM_OVERRIDE_PRODUCER=producer llvm-lto2 dump-symtab %t/macho.bc | FileCheck --check-prefix=MACHO %s
; RUN: env LLVM_OVERRIDE_PRODUCER=consumer llvm-lto2 dump-symtab %t/macho.bc | FileCheck --check-prefix=MACHO %s

;--- elf.ll
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

declare ptr @my_alloc(i64, i64) allockind("alloc,uninitialized,aligned") "alloc-family"="my_alloc" "alloc-variant-zeroed"="my_alloc_zeroed"
; Second declaration referencing the same zeroed variant should be deduplicated.
declare ptr @my_alloc_dup(i64, i64) allockind("alloc,uninitialized,aligned") "alloc-family"="my_alloc" "alloc-variant-zeroed"="my_alloc_zeroed"

; Zeroed variant already defined in this module should not produce a duplicate.
declare ptr @in_mod_alloc(i64) allockind("alloc,uninitialized") "alloc-family"="in_mod" "alloc-variant-zeroed"="in_mod_zeroed"
define ptr @in_mod_zeroed(i64 %n) allockind("alloc,zeroed") "alloc-family"="in_mod" {
  ret ptr null
}

; ELF:      DU-----X my_alloc
; ELF-NEXT: DU-----X my_alloc_dup
; ELF-NEXT: DU-----X in_mod_alloc
; ELF-NEXT: D------X in_mod_zeroed
; ELF-NEXT: DU-----X my_alloc_zeroed
; ELF-NOT:  my_alloc_zeroed
; ELF-NOT:  in_mod_zeroed

; ELF-NM-DAG: U my_alloc
; ELF-NM-DAG: U my_alloc_zeroed
; ELF-NM-DAG: T in_mod_zeroed

;--- macho.ll
target datalayout = "e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-apple-darwin"

declare ptr @my_alloc(i64) allockind("alloc,uninitialized") "alloc-family"="my_alloc" "alloc-variant-zeroed"="my_alloc_zeroed"
declare ptr @raw_alloc(i64) allockind("alloc,uninitialized") "alloc-family"="raw_alloc" "alloc-variant-zeroed"="\01raw_zeroed"

; MACHO:      DU-----X _my_alloc
; MACHO-NEXT: DU-----X _raw_alloc
; MACHO-NEXT: DU-----X _my_alloc_zeroed
; MACHO-NEXT: DU-----X raw_zeroed
