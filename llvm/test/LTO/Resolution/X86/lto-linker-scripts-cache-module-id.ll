; ThinLTO cache entries depend on ModuleID when linker section suffixes embed
; that ID in the object.
; RUN: rm -rf %t %t.cache && split-file %s %t
; RUN: mkdir -p %t/d1 %t/d2
; RUN: opt -module-hash -module-summary -passes=assign-sections-to-globals \
; RUN:   %t/callee.ll -o %t/d1/callee.bc
; RUN: opt -module-hash -module-summary -passes=assign-sections-to-globals \
; RUN:   %t/caller.ll -o %t/d1/caller.bc
; RUN: cp %t/d1/callee.bc %t/d2/callee.bc
; RUN: cp %t/d1/caller.bc %t/d2/caller.bc
; RUN: llvm-lto2 run %t/d1/callee.bc %t/d1/caller.bc -O0 -o %t/d1/out \
; RUN:   -cache-dir=%t.cache -r=%t/d1/callee.bc,callee,pxoX \
; RUN:   -r=%t/d1/callee.bc,g,px -r=%t/d1/caller.bc,caller,pxoY \
; RUN:   -r=%t/d1/caller.bc,callee,
; RUN: llvm-lto2 run %t/d2/callee.bc %t/d2/caller.bc -O0 -o %t/d2/out \
; RUN:   -cache-dir=%t.cache -r=%t/d2/callee.bc,callee,pxoX \
; RUN:   -r=%t/d2/callee.bc,g,px -r=%t/d2/caller.bc,caller,pxoY \
; RUN:   -r=%t/d2/caller.bc,callee,
; RUN: llvm-readelf -S -W %t/d2/out.1 | FileCheck %s --check-prefix=CALLEE
; RUN: llvm-readelf -S -W %t/d2/out.2 | FileCheck %s --check-prefix=CALLER
; RUN: ls %t.cache | count 4

; CALLEE: .text^^{{.*}}d2/callee.bc
; CALLER: .text^^{{.*}}d2/caller.bc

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
