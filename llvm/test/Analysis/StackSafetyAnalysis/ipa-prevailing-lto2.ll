; REQUIRES: aarch64-registered-target

; When a function has more than one definition, the summary of the one that
; prevails when linking is used. The thin link knows which one it is, but the
; backend, which checks the callers, only has the index, where the copies that
; do not prevail have normally been made available_externally. The cases where
; they have not are the ones with an alias.

; RUN: rm -rf %t && split-file %s %t
; RUN: opt -module-summary -stack-safety-run %t/caller.ll -o %t/caller.bc
; RUN: opt -module-summary -stack-safety-run %t/small.ll -o %t/small.bc
; RUN: opt -module-summary -stack-safety-run %t/big.ll -o %t/big.bc
; RUN: opt -module-summary -stack-safety-run %t/sw-caller.ll -o %t/sw-caller.bc
; RUN: opt -module-summary -stack-safety-run %t/sw-a.ll -o %t/sw-a.bc
; RUN: opt -module-summary -stack-safety-run %t/sw-b.ll -o %t/sw-b.bc
; RUN: opt -module-summary -stack-safety-run %t/ai-caller.ll -o %t/ai-caller.bc
; RUN: opt -module-summary -stack-safety-run %t/ai-fwd.ll -o %t/ai-fwd.bc
; RUN: opt -module-summary -stack-safety-run %t/ai-big.ll -o %t/ai-big.bc

; Two copies of a linkonce_odr function, the first or the second one prevails.
; RUN: llvm-lto2 run %t/caller.bc %t/small.bc %t/big.bc -o %t/lto \
; RUN:  -stack-safety-print -stack-safety-run -thinlto-threads 1 -O0 \
; RUN:  -r %t/caller.bc,_CallDup,px -r %t/caller.bc,_Dup, \
; RUN:  -r %t/small.bc,_Dup,px -r %t/big.bc,_Dup,x \
; RUN:    2>&1 | FileCheck %s --check-prefixes=CHECK,SMALL
; RUN: llvm-lto2 run %t/caller.bc %t/small.bc %t/big.bc -o %t/lto \
; RUN:  -stack-safety-print -stack-safety-run -thinlto-threads 1 -O0 \
; RUN:  -r %t/caller.bc,_CallDup,px -r %t/caller.bc,_Dup, \
; RUN:  -r %t/small.bc,_Dup,x -r %t/big.bc,_Dup,px \
; RUN:    2>&1 | FileCheck %s --check-prefixes=CHECK,BIG

; A strong definition and a weak one: the strong one prevails whichever module
; it is in.
; RUN: llvm-lto2 run %t/sw-caller.bc %t/sw-a.bc %t/sw-b.bc -o %t/lto \
; RUN:  -stack-safety-print -stack-safety-run -thinlto-threads 1 -O0 \
; RUN:  -r %t/sw-caller.bc,_CallStrongSmall,px -r %t/sw-caller.bc,_CallStrongBig,px \
; RUN:  -r %t/sw-caller.bc,_StrongSmall, -r %t/sw-caller.bc,_StrongBig, \
; RUN:  -r %t/sw-a.bc,_StrongSmall,px -r %t/sw-a.bc,_StrongBig,x \
; RUN:  -r %t/sw-b.bc,_StrongSmall,x -r %t/sw-b.bc,_StrongBig,px \
; RUN:    2>&1 | FileCheck %s --check-prefix=STRONG

; None of the copies prevails (the definition that is used is in a native object).
; RUN: llvm-lto2 run %t/caller.bc %t/small.bc %t/big.bc -o %t/lto \
; RUN:  -stack-safety-print -stack-safety-run -thinlto-threads 1 -O0 \
; RUN:  -r %t/caller.bc,_CallDup,px -r %t/caller.bc,_Dup, \
; RUN:  -r %t/small.bc,_Dup,x -r %t/big.bc,_Dup,x \
; RUN:    2>&1 | FileCheck %s --check-prefixes=CHECK,NATIVE

; The copy that does not prevail has an alias, so it is not made
; available_externally, and the backend can not tell which of the copies is used
; when it looks at the callee of CallDup. The accesses that were combined in the
; thin link, with the information on which one prevails, are used for CallFwd.
; RUN: llvm-lto2 run %t/ai-caller.bc %t/ai-fwd.bc %t/small.bc %t/ai-big.bc -o %t/lto \
; RUN:  -stack-safety-print -stack-safety-run -thinlto-threads 1 -O0 \
; RUN:  -r %t/ai-caller.bc,_CallFwd,px -r %t/ai-caller.bc,_CallDup,px \
; RUN:  -r %t/ai-caller.bc,_Fwd, -r %t/ai-caller.bc,_Dup, \
; RUN:  -r %t/ai-fwd.bc,_Fwd,px -r %t/ai-fwd.bc,_Dup, \
; RUN:  -r %t/small.bc,_Dup,px \
; RUN:  -r %t/ai-big.bc,_Dup,x -r %t/ai-big.bc,_DupAlias,px \
; RUN:    2>&1 | FileCheck %s --check-prefix=ALIAS

;--- caller.ll
target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128"
target triple = "arm64-apple-macosx"

declare void @Dup(ptr)

define void @CallDup() {
; CHECK-LABEL: @CallDup dso_preemptable{{$}}
; SMALL: [1]: [0,1), @Dup(arg0, [0,1)){{$}}
; BIG: [1]: [0,8), @Dup(arg0, [0,1)){{$}}
; NATIVE: [1]: full-set, @Dup(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @Dup(ptr %x)
  ret void
}

;--- small.ll
target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128"
target triple = "arm64-apple-macosx"

define linkonce_odr void @Dup(ptr %p) {
  store i8 0, ptr %p
  ret void
}

;--- big.ll
target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128"
target triple = "arm64-apple-macosx"

define linkonce_odr void @Dup(ptr %p) {
  store i64 0, ptr %p
  ret void
}

;--- sw-caller.ll
target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128"
target triple = "arm64-apple-macosx"

declare void @StrongSmall(ptr)
declare void @StrongBig(ptr)

define void @CallStrongSmall() {
; STRONG-LABEL: @CallStrongSmall dso_preemptable{{$}}
; STRONG: [1]: [0,1), @StrongSmall(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @StrongSmall(ptr %x)
  ret void
}

define void @CallStrongBig() {
; STRONG-LABEL: @CallStrongBig dso_preemptable{{$}}
; STRONG: [1]: [0,8), @StrongBig(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @StrongBig(ptr %x)
  ret void
}

;--- sw-a.ll
target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128"
target triple = "arm64-apple-macosx"

define void @StrongSmall(ptr %p) {
  store i8 0, ptr %p
  ret void
}

define weak void @StrongBig(ptr %p) {
  store i8 0, ptr %p
  ret void
}

;--- sw-b.ll
target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128"
target triple = "arm64-apple-macosx"

define weak void @StrongSmall(ptr %p) {
  store i64 0, ptr %p
  ret void
}

define void @StrongBig(ptr %p) {
  store i64 0, ptr %p
  ret void
}

;--- ai-caller.ll
target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128"
target triple = "arm64-apple-macosx"

declare void @Fwd(ptr)
declare void @Dup(ptr)

define void @CallFwd() {
; ALIAS-LABEL: @CallFwd dso_preemptable{{$}}
; ALIAS: [1]: [0,1), @Fwd(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @Fwd(ptr %x)
  ret void
}

define void @CallDup() {
; ALIAS-LABEL: @CallDup dso_preemptable{{$}}
; ALIAS: [1]: full-set, @Dup(arg0, [0,1)){{$}}
  %x = alloca i8
  call void @Dup(ptr %x)
  ret void
}

;--- ai-fwd.ll
target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128"
target triple = "arm64-apple-macosx"

declare void @Dup(ptr)

define void @Fwd(ptr %p) {
  call void @Dup(ptr %p)
  ret void
}

;--- ai-big.ll
target datalayout = "e-m:o-i64:64-i128:128-n32:64-S128"
target triple = "arm64-apple-macosx"

define linkonce_odr void @Dup(ptr %p) {
  store i64 0, ptr %p
  ret void
}

@DupAlias = linkonce_odr alias void (ptr), ptr @Dup
