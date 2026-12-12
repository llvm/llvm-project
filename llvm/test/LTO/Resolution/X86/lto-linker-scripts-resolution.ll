; ThinLTO linker section mappings must distinguish local symbols from globals
; with the same name, and only the prevailing ODR copy may supply a mapping.
; RUN: split-file %s %t
; RUN: opt -module-hash -module-summary %t/global.ll -o %t/global.bc
; RUN: opt -module-hash -module-summary %t/local.ll -o %t/local.bc
; RUN: llvm-lto2 run %t/global.bc %t/local.bc -o %t/collision.o \
; RUN:   -thinlto-distributed-indexes -include-local-symbols \
; RUN:   -r=%t/global.bc,g,pxoglobal -r=%t/global.bc,global_user,px \
; RUN:   -r=%t/local.bc,g,pxolocal -r=%t/local.bc,local_user,px
; RUN: llvm-dis -o - %t/global.bc.thinlto.bc | FileCheck %s --check-prefix=GLOBAL
; RUN: llvm-dis -o - %t/local.bc.thinlto.bc | FileCheck %s --check-prefix=LOCAL
; RUN: opt -module-hash -module-summary %t/weak1.ll -o %t/weak1.bc
; RUN: opt -module-hash -module-summary %t/weak2.ll -o %t/weak2.bc
; RUN: llvm-lto2 run %t/weak1.bc %t/weak2.bc -o %t/weak-forward.o \
; RUN:   -thinlto-distributed-indexes -r=%t/weak1.bc,weak,pxofirst \
; RUN:   -r=%t/weak2.bc,weak,xosecond
; RUN: llvm-dis -o - %t/weak1.bc.thinlto.bc | FileCheck %s --check-prefix=WEAK
; RUN: llvm-dis -o - %t/weak2.bc.thinlto.bc | FileCheck %s --check-prefix=WEAK
; RUN: llvm-lto2 run %t/weak2.bc %t/weak1.bc -o %t/weak-reverse.o \
; RUN:   -thinlto-distributed-indexes -r=%t/weak1.bc,weak,pxofirst \
; RUN:   -r=%t/weak2.bc,weak,xosecond
; RUN: llvm-dis -o - %t/weak1.bc.thinlto.bc | FileCheck %s --check-prefix=WEAK
; RUN: llvm-dis -o - %t/weak2.bc.thinlto.bc | FileCheck %s --check-prefix=WEAK

; GLOBAL: sectionInfo: (outputSectionName: "global")
; GLOBAL-NOT: sectionInfo: (outputSectionName: "local")
; LOCAL: sectionInfo: (outputSectionName: "local")
; LOCAL-NOT: sectionInfo: (outputSectionName: "global")
; WEAK: sectionInfo: (outputSectionName: "first")
; WEAK-NOT: sectionInfo: (outputSectionName: "second")

;--- global.ll
target triple = "x86_64-unknown-linux-gnu"

@g = global i32 1

define i32 @global_user() {
  %v = load i32, ptr @g
  ret i32 %v
}

;--- local.ll
target triple = "x86_64-unknown-linux-gnu"

@g = internal global i32 2

define i32 @local_user() {
  %v = load i32, ptr @g
  ret i32 %v
}

;--- weak1.ll
target triple = "x86_64-unknown-linux-gnu"

define linkonce_odr void @weak() {
  ret void
}

;--- weak2.ll
target triple = "x86_64-unknown-linux-gnu"

define linkonce_odr void @weak() {
  ret void
}
