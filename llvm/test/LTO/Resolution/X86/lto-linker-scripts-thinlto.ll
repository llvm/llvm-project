; ThinLTO
; RUN: rm -rf %t && mkdir %t
; RUN: opt -module-hash -module-summary -passes=assign-sections-to-globals %s -o %t/input.bc
; RUN: llvm-lto2 run %t/input.bc -O0 -r %t/input.bc,foo,pxofoo -r %t/input.bc,g,pxobar -o %t/linked.o -select-save-temps=precodegen,combinedindex -include-local-symbols
; RUN: llvm-objdump --syms %t/linked.o.1 | FileCheck %s
; RUN: opt -S %t/linked.o.1.5.precodegen.bc | FileCheck -check-prefix=IR %s
; RUN: llvm-dis -o - %t/linked.o.index.bc | FileCheck -check-prefix=INDEX %s
; RUN: llvm-lto2 run %t/input.bc -O0 \
; RUN:   -r %t/input.bc,foo,pxofoo -r %t/input.bc,g,pxobar -o %t/merged.o \
; RUN:   -select-save-temps=precodegen -include-local-symbols \
; RUN:   -thinlto-assume-merged
; RUN: opt -S %t/merged.o.1.5.precodegen.bc | FileCheck --check-prefix=MERGED %s
; RUN: rm -rf %t.cache
; RUN: llvm-lto2 run %t/input.bc -O0 -r %t/input.bc,foo,pxoone -r %t/input.bc,g,pxobar -o %t/cache1.o -cache-dir %t.cache -select-save-temps=precodegen -include-local-symbols
; RUN: opt -S %t/cache1.o.1.5.precodegen.bc | FileCheck %s --check-prefix=CACHE1
; RUN: llvm-lto2 run %t/input.bc -O0 -r %t/input.bc,foo,pxotwo -r %t/input.bc,g,pxobar -o %t/cache2.o -cache-dir %t.cache -select-save-temps=precodegen -include-local-symbols
; RUN: opt -S %t/cache2.o.1.5.precodegen.bc | FileCheck %s --check-prefix=CACHE2
; RUN: ls %t.cache | count 2

; CHECK: 0000000000000000 l O .bss^^{{.*}}input.bc 0000000000000004 g
; CHECK: 0000000000000000 g F .text^^{{.*}}input.bc 0000000000000008 foo

; IR: @g = internal global i32 0, section ".bss^^{{.*}}", !guid !0 #0
; IR: define ptr @foo() #1 section ".text^^{{.*}}" !guid !1 {
; IR: attributes #0 = { "linker_output_section"="bar" }
; IR: attributes #1 = { "linker_output_section"="foo" }

; MERGED: @g = internal global i32 0, section ".bss^^{{.*}}input.bc", !guid !{{[0-9]+}} #[[GATTR:[0-9]+]]
; MERGED: define ptr @foo() #[[FATTR:[0-9]+]] section ".text^^{{.*}}input.bc" !guid !{{[0-9]+}} {
; MERGED: attributes #[[GATTR]] = { "linker_output_section"="bar" }
; MERGED: attributes #[[FATTR]] = { "linker_output_section"="foo" }

; INDEX: sectionInfo: (outputSectionName: "foo"))
; INDEX: sectionInfo: (outputSectionName: "bar"))
; CACHE1: attributes #[[CACHE1ATTR:[0-9]+]] = { "linker_output_section"="one" }
; CACHE2: attributes #[[CACHE2ATTR:[0-9]+]] = { "linker_output_section"="two" }

source_filename = "lto-linker-scripts-thinlto.ll"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@g = internal global i32 0

define ptr @foo(){
  ret ptr @g
}
