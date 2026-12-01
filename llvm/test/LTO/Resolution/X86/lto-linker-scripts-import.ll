; Imported ThinLTO definitions retain their defining GUID's output section,
; and functions in different output sections are not inlined together.
; RUN: split-file %s %t
; RUN: opt -module-hash -module-summary %t/caller.ll -o %t/caller.bc
; RUN: opt -module-hash -module-summary %t/callee.ll -o %t/callee.bc
; RUN: llvm-lto2 run %t/caller.bc %t/callee.bc -o %t/out -O2 \
; RUN:   -r=%t/caller.bc,caller,pxocaller-section \
; RUN:   -r=%t/caller.bc,callee, \
; RUN:   -r=%t/callee.bc,callee,pxocallee-section \
; RUN:   -select-save-temps=import,precodegen
; RUN: opt -S %t/out.1.3.import.bc | FileCheck %s --check-prefix=IMPORT
; RUN: opt -S %t/out.1.5.precodegen.bc | FileCheck %s --check-prefix=OPT

; IMPORT: define void @caller()
; IMPORT: call void @callee()
; IMPORT: define available_externally void @callee(){{.*}}#[[CALLEE:[0-9]+]]
; IMPORT: attributes #[[CALLEE]] = {{.*}}"linker_output_section"="callee-section"
; OPT: define void @caller()
; OPT: call void @callee()
; OPT: declare void @callee()

;--- caller.ll
target triple = "x86_64-unknown-linux-gnu"

define void @caller() section ".text.caller" {
  call void @callee()
  ret void
}

declare void @callee()

;--- callee.ll
target triple = "x86_64-unknown-linux-gnu"

define void @callee() section ".text.callee" {
  ret void
}
