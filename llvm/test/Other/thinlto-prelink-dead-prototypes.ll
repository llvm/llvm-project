; The passes that the OptimizerLastEP callbacks add can declare functions and
; variables that they do not use. For example, the AddressSanitizer pass
; declares many functions of its runtime library, and a module uses only some
; of them. Make sure that the ThinLTO pre-link pipeline removes the
; declarations that the module does not use. At O1 and higher levels, the
; default pipeline and the full LTO pre-link pipeline also remove them. A
; declaration that stays is an undefined symbol in the symbol table of the
; bitcode file.

; RUN: opt -passes='thinlto-pre-link<O2>' -passes-ep-optimizer-last=asan -S %s \
; RUN:   | FileCheck %s --implicit-check-not='declare '
; RUN: opt -passes='lto-pre-link<O2>' -passes-ep-optimizer-last=asan -S %s \
; RUN:   | FileCheck %s --implicit-check-not='declare '
; RUN: opt -passes='default<O2>' -passes-ep-optimizer-last=asan -S %s \
; RUN:   | FileCheck %s --implicit-check-not='declare '

;; The symbol table of the bitcode file has an undefined symbol only for a
;; symbol that the module uses.
; RUN: opt -passes='thinlto-pre-link<O2>' -passes-ep-optimizer-last=asan \
; RUN:   -thinlto-bc -o %t.bc %s
; RUN: llvm-nm %t.bc | FileCheck %s --check-prefix=NM --implicit-check-not=' U '

target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"

;; The checks are in the sequence of the output. Thus, FileCheck applies
;; --implicit-check-not before the first match, between the matches, and after
;; the last match.
; CHECK: declare void @__asan_report_load4(i64)
; CHECK: declare void @__asan_init()
; CHECK: declare void @__asan_version_mismatch_check_v{{[0-9]+}}()

; NM:      U __asan_init
; NM-NEXT: U __asan_report_load4
; NM-NEXT: U __asan_shadow_memory_dynamic_address
; NM-NEXT: U __asan_version_mismatch_check_v{{[0-9]+}}

define i32 @f(ptr %p) sanitize_address {
  %v = load i32, ptr %p
  ret i32 %v
}
