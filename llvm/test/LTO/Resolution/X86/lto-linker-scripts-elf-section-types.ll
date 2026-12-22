; Adding the ThinLTO ModuleID suffix must preserve ELF special section types.
; RUN: mkdir -p %t
; RUN: opt -module-summary %s -o %t.bc
; RUN: llvm-lto2 run %t.bc -O0 -o %t/out \
; RUN:   -r=%t.bc,f,px -r=%t.bc,ia,pxoInit \
; RUN:   -r=%t.bc,fa,pxoFini -r=%t.bc,pia,pxoPreinit
; RUN: llvm-readelf -S -W %t/out.1 | FileCheck %s

; CHECK: .init_array^^{{.*}} INIT_ARRAY
; CHECK: .fini_array^^{{.*}} FINI_ARRAY
; CHECK: .preinit_array^^{{.*}} PREINIT_ARRAY

target triple = "x86_64-unknown-linux-gnu"

define void @f() {
  ret void
}

@ia = global ptr @f, section ".init_array"
@fa = global ptr @f, section ".fini_array"
@pia = global ptr @f, section ".preinit_array"
