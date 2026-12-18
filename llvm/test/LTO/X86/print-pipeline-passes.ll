; RUN: llvm-as < %s >%t.bc
; RUN: llvm-lto -force-new-pm-codegen=false -print-pipeline-passes -exported-symbol=_f -o /dev/null %t.bc 2>&1 | FileCheck %s --check-prefix=LEGACY

; TODO: Remove double naming once we fully migrate to NewPM
; RUN: llvm-lto -force-new-pm-codegen=true -print-pipeline-passes -exported-symbol=_f -o /dev/null %t.bc 2>&1 | FileCheck %s --check-prefix=NPM

; LEGACY: pipeline-passes: verify,{{.*}},verify

; NPM:      pipeline-passes: verify,{{.*}},verify
; NPM-NEXT: {{.*}}objc-arc-contract{{.*}}x86-isel{{.*}}x86-asm-printer

target datalayout = "e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-apple-macosx10.10.0"


define void @f() {
entry:
  ret void
}
