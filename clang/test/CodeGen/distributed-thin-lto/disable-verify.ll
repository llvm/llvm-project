; REQUIRES: x86-registered-target

;; Validate that distributed ThinLTO respects -disable-llvm-verifier,
;; -fno-verify-intermediate-code, and -fverify-intermediate-code.

; RUN: opt -thinlto-bc -o %t.o %s

; RUN: llvm-lto2 run -thinlto-distributed-indexes %t.o \
; RUN:   -o %t2.index \
; RUN:   -r=%t.o,main,px

; RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -emit-obj \
; RUN:   -fthinlto-index=%t.o.thinlto.bc -fdebug-pass-manager \
; RUN:   -disable-llvm-verifier -o %t.native.o -x ir %t.o 2>&1 \
; RUN:   | FileCheck %s --implicit-check-not="Running pass: VerifierPass" \
; RUN:     --check-prefix=NOVERIFY

; RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -emit-obj \
; RUN:   -fthinlto-index=%t.o.thinlto.bc -fdebug-pass-manager \
; RUN:   -o %t.native.o -x ir %t.o 2>&1 \
; RUN:   | FileCheck %s --check-prefix=VERIFY

; RUN: %clang --target=x86_64-unknown-linux-gnu -O2 -c \
; RUN:   -fthinlto-index=%t.o.thinlto.bc -fno-verify-intermediate-code \
; RUN:   -Xclang -fdebug-pass-manager -o %t.native.o -x ir %t.o 2>&1 \
; RUN:   | FileCheck %s --implicit-check-not="Running pass: VerifierPass" \
; RUN:     --check-prefix=NOVERIFY

; RUN: %clang --target=x86_64-unknown-linux-gnu -O2 -c \
; RUN:   -fthinlto-index=%t.o.thinlto.bc -fverify-intermediate-code \
; RUN:   -Xclang -fdebug-pass-manager -o %t.native.o -x ir %t.o 2>&1 \
; RUN:   | FileCheck %s --check-prefix=VERIFY

;; The NOVERIFY runs use --implicit-check-not="Running pass: VerifierPass", so
;; FileCheck fails if the verifier runs at any point. The check below only
;; confirms that the ThinLTO backend pipeline actually ran.
; NOVERIFY: Running pass: WholeProgramDevirtPass

; VERIFY: Running pass: VerifierPass on [module]
; VERIFY: Running pass: WholeProgramDevirtPass
; VERIFY: Running pass: VerifierPass on [module]

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define i32 @main() {
entry:
  ret i32 0
}

