; Check that .register declarations are tracked across module-level and
; function inline asm statements and the declarations that the code generator
; emits, like GNU as does for the whole file.

; RUN: rm -rf %t && split-file %s %t && cd %t
; RUN: llc -filetype=obj ok.ll -o ok.o
; RUN: llvm-readelf -s ok.o | FileCheck %s --check-prefix=OK \
; RUN:   --implicit-check-not=REGISTER
; RUN: not llc -filetype=obj asm-asm.ll -o /dev/null 2>&1 | \
; RUN:   FileCheck %s --check-prefix=ASM-ASM
; RUN: not llc -filetype=obj codegen-asm.ll -o /dev/null 2>&1 | \
; RUN:   FileCheck %s --check-prefix=CODEGEN-ASM
; RUN: not llc -filetype=obj asm-codegen.ll -o /dev/null 2>&1 | \
; RUN:   FileCheck %s --check-prefix=ASM-CODEGEN
; RUN: llc -filetype=obj module-ok.ll -o module-ok.o
; RUN: llvm-readelf -s module-ok.o | FileCheck %s --check-prefix=OK \
; RUN:   --implicit-check-not=REGISTER
; RUN: not llc -filetype=obj module-asm.ll -o /dev/null 2>&1 | \
; RUN:   FileCheck %s --check-prefix=MODULE-ASM
; RUN: not llc -filetype=obj module-codegen.ll -o /dev/null 2>&1 | \
; RUN:   FileCheck %s --check-prefix=ASM-CODEGEN

; OK-DAG: 0000000000000002 0 REGISTER GLOBAL DEFAULT UND {{$}}
; OK-DAG: 0000000000000003 0 REGISTER GLOBAL DEFAULT UND myreg

; ASM-ASM:     error: redefinition of global register
; ASM-ASM-NEXT: .register %g3, #scratch

; CODEGEN-ASM:     error: redefinition of global register
; CODEGEN-ASM-NEXT: .register %g2, foo

; ASM-CODEGEN: error: redefinition of global register %g2

; MODULE-ASM:      error: redefinition of global register
; MODULE-ASM-NEXT: .register %g3, #ignore

;--- ok.ll
target triple = "sparcv9-unknown-linux-gnu"

define void @f() {
  call void asm sideeffect ".register %g3, myreg", ""()
  ret void
}

define void @g() {
  call void asm sideeffect ".register %g3, myreg", ""()
  ret void
}

define void @uses_g2() {
  call void asm sideeffect "", "{g2}"(i64 1)
  ret void
}

define void @scratch_g2() {
  call void asm sideeffect ".register %g2, #scratch", ""()
  ret void
}

;--- asm-asm.ll
target triple = "sparcv9-unknown-linux-gnu"

define void @f() {
  call void asm sideeffect ".register %g3, myreg", ""()
  ret void
}

define void @g() {
  call void asm sideeffect ".register %g3, #scratch", ""()
  ret void
}

;--- codegen-asm.ll
target triple = "sparcv9-unknown-linux-gnu"

define void @uses_g2() {
  call void asm sideeffect "", "{g2}"(i64 1)
  ret void
}

define void @named_g2() {
  call void asm sideeffect ".register %g2, foo", ""()
  ret void
}

;--- asm-codegen.ll
target triple = "sparcv9-unknown-linux-gnu"

define void @named_g2() {
  call void asm sideeffect ".register %g2, foo", ""()
  ret void
}

define void @uses_g2() {
  call void asm sideeffect "", "{g2}"(i64 1)
  ret void
}

;--- module-ok.ll
target triple = "sparcv9-unknown-linux-gnu"

module asm ".register %g3, myreg"
module asm ".register %g2, #scratch"

define void @f() {
  call void asm sideeffect ".register %g3, myreg", ""()
  ret void
}

define void @uses_g2() {
  call void asm sideeffect "", "{g2}"(i64 1)
  ret void
}

;--- module-asm.ll
target triple = "sparcv9-unknown-linux-gnu"

module asm ".register %g3, myreg"

define void @f() {
  call void asm sideeffect ".register %g3, #ignore", ""()
  ret void
}

;--- module-codegen.ll
target triple = "sparcv9-unknown-linux-gnu"

module asm ".register %g2, foo"

define void @uses_g2() {
  call void asm sideeffect "", "{g2}"(i64 1)
  ret void
}
