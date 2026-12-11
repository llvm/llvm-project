; Test BorrowSanitizerPass registration and required-pass behavior in PassBuilder.

; Verify "bsan" is registered as a module pass.
; RUN: opt --print-passes | FileCheck %s --check-prefix=PRINT-PASSES

; Verify "bsan" can be invoked both directly and inside an explicit module() pipeline.
; RUN: opt -passes=bsan -debug-pass-manager -disable-output %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=PASS-EXEC
; RUN: opt -passes='module(bsan)' -debug-pass-manager -disable-output %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=PASS-EXEC

; Verify BorrowSanitizerPass is a required pass (RequiredPassInfoMixin) and is
; not skipped under opt-bisect.
; RUN: opt -passes=bsan -opt-bisect-limit=0 -debug-pass-manager -disable-output %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=REQUIRED

; Verify BorrowSanitizerPass preserves analyses and leaves an unsanitized module unchanged.
; RUN: opt -passes='require<no-op-module>,bsan' -debug-pass-manager -disable-output %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=PRESERVE
; RUN: opt -passes=bsan -S %s \
; RUN:   | FileCheck %s --check-prefix=IR \
; RUN:     --implicit-check-not='__bsan_' --implicit-check-not='bsan.module_ctor'

target triple = "x86_64-unknown-linux-gnu"

; PRINT-PASSES: Module passes:
; PRINT-PASSES-NOT: Module passes with params:
; PRINT-PASSES: {{^}}  bsan{{$}}

; PASS-EXEC: Running pass: BorrowSanitizerPass

; REQUIRED-NOT: BISECT: {{.*}}BorrowSanitizerPass
; REQUIRED-NOT: Skipping pass: BorrowSanitizerPass
; REQUIRED: Running pass: BorrowSanitizerPass

; PRESERVE: Running analysis: NoOpModuleAnalysis
; PRESERVE: Running pass: BorrowSanitizerPass
; PRESERVE-NOT: Invalidating analysis: NoOpModuleAnalysis

; IR-LABEL: define i32 @unsanitized(i32 %x) {
; IR-NEXT:   %res = add i32 %x, 1
; IR-NEXT:   ret i32 %res
; IR-NEXT: }

define i32 @unsanitized(i32 %x) {
  %res = add i32 %x, 1
  ret i32 %res
}
