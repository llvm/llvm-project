; Changing output sections for a caller and an imported callee must miss the
; ThinLTO cache and prevent inlining across the newly distinct sections.
; RUN: rm -rf %t %t.cache && split-file %s %t
; RUN: opt -module-hash -module-summary -passes=assign-sections-to-globals \
; RUN:   %t/caller.ll -o %t/caller.bc
; RUN: opt -module-hash -module-summary -passes=assign-sections-to-globals \
; RUN:   %t/callee.ll -o %t/callee.bc
; RUN: llvm-lto2 run %t/caller.bc %t/callee.bc -O2 -o %t/same.o \
; RUN:   -cache-dir=%t.cache -select-save-temps=precodegen \
; RUN:   -r=%t/caller.bc,caller,pxoS -r=%t/caller.bc,callee, \
; RUN:   -r=%t/callee.bc,callee,pxoS -r=%t/callee.bc,g,px
; RUN: opt -S %t/same.o.1.5.precodegen.bc | FileCheck %s --check-prefix=SAME
; RUN: llvm-lto2 run %t/caller.bc %t/callee.bc -O2 -o %t/different.o \
; RUN:   -cache-dir=%t.cache -select-save-temps=precodegen \
; RUN:   -r=%t/caller.bc,caller,pxoY -r=%t/caller.bc,callee, \
; RUN:   -r=%t/callee.bc,callee,pxoX -r=%t/callee.bc,g,px
; RUN: opt -S %t/different.o.1.5.precodegen.bc | FileCheck %s --check-prefix=DIFFERENT
; RUN: ls %t.cache | count 4

; SAME: define void @caller()
; SAME-NOT: call void @callee()
; SAME: store i32 1, ptr @g
; DIFFERENT: define void @caller()
; DIFFERENT: call void @callee()

;--- caller.ll
target triple = "x86_64-unknown-linux-gnu"

declare void @callee()

define void @caller() {
  call void @callee()
  ret void
}

;--- callee.ll
target triple = "x86_64-unknown-linux-gnu"

@g = global i32 0

define void @callee() {
  store i32 1, ptr @g
  ret void
}
