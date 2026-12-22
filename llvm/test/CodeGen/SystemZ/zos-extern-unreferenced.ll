; Test that external symbols that are declared but never referenced are still
; written to the object file. A symbol is made known to the assembler by the
; symbol attribute (here: weak or global) that is emitted for it.
; RUN: llc < %s -mtriple=s390x-ibm-zos --filetype=obj | \
; RUN:   od -Ax -tx1 -v | FileCheck --check-prefix=CHECKOBJ --ignore-case %s

; The last bytes of the ESD records: behavioral attributes 4-9 (binding
; strength in byte 4: 1 = weak), name length and name.
; ER uwf (weak):
; CHECKOBJ: {{^[0-9a-f]+}} 01 04 20 00 00 00 00 03 a4 a6 86
; PR uwv (weak external data):
; CHECKOBJ: {{^[0-9a-f]+}} 01 04 24 00 00 00 00 03 a4 a6 a5
; PR uv (external data):
; CHECKOBJ: {{^[0-9a-f]+}} 00 04 24 00 00 00 00 02 a4 a5

declare extern_weak void @uwf()
@uwv = extern_weak global i32
@uv = external global i32

define void @f() {
  ret void
}
