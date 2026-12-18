; Verify that distributed ThinLTO indexes contain only section mappings needed
; by that module.
; RUN: split-file %s %t
; RUN: opt -module-hash -module-summary %t/a.ll -o %t/a.bc
; RUN: opt -module-hash -module-summary %t/b.ll -o %t/b.bc
; RUN: llvm-lto2 run %t/a.bc %t/b.bc -o %t/out -thinlto-distributed-indexes \
; RUN:   -r=%t/a.bc,foo,pxofoo -r=%t/a.bc,bar, \
; RUN:   -r=%t/b.bc,bar,pxobar -r=%t/b.bc,baz,pxobaz
; RUN: llvm-dis -o - %t/a.bc.thinlto.bc | FileCheck %s --check-prefix=A
; RUN: llvm-dis -o - %t/b.bc.thinlto.bc | FileCheck %s --check-prefix=B

; A-NOT: sectionInfo: (outputSectionName: "bar")
; A: sectionInfo: (outputSectionName: "foo")
; A-NOT: sectionInfo: (outputSectionName: "bar")
; A-NOT: sectionInfo: (outputSectionName: "baz")
; B: sectionInfo: (outputSectionName: "baz")
; B: sectionInfo: (outputSectionName: "bar")
; B-NOT: sectionInfo: (outputSectionName: "foo")

;--- a.ll
target triple = "x86_64-unknown-linux-gnu"

define void @foo() {
  call void @bar()
  ret void
}

declare void @bar()

;--- b.ll
target triple = "x86_64-unknown-linux-gnu"

define void @bar() {
  ret void
}

define void @baz() {
  ret void
}
