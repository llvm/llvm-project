;; !kcfi_type of a function definition is written as a module-level attachment
;; rather than with the function body, so that it can be read without
;; materializing the function. It must be written only once, since the reader
;; adds attachments instead of replacing them.

; RUN: llvm-as %s -o %t.bc
; RUN: llvm-bcanalyzer -dump %t.bc | FileCheck %s --check-prefix=BC
; RUN: llvm-dis %t.bc -o - | FileCheck %s

;; One module-level attachment each for the declaration and the two definitions
;; with !kcfi_type, and none in the function blocks: @def has no other
;; attachment, and the one for @def_with_other only has its !prof.
; BC:      <METADATA_BLOCK
; BC:      <GLOBAL_DECL_ATTACHMENT
; BC-NEXT: <GLOBAL_DECL_ATTACHMENT
; BC-NEXT: <GLOBAL_DECL_ATTACHMENT
; BC-NOT:  <GLOBAL_DECL_ATTACHMENT
; BC:      <FUNCTION_BLOCK
; BC-NOT:  <ATTACHMENT
; BC:      <FUNCTION_BLOCK
; BC:      <ATTACHMENT op0=2 op1=
; BC-NOT:  <ATTACHMENT
; BC:      <FUNCTION_BLOCK
; BC-NOT:  <ATTACHMENT

; CHECK: define void @def() !kcfi_type ![[#TYPE:]] {
; CHECK: define void @def_with_other() !prof ![[#PROF:]] !kcfi_type ![[#TYPE]] {
; CHECK: define void @untyped() {
; CHECK: declare !kcfi_type ![[#TYPE]] void @decl()
; CHECK: ![[#TYPE]] = !{i32 12345678}
; CHECK: ![[#PROF]] = !{!"function_entry_count", i64 1}

define void @def() !kcfi_type !0 {
  ret void
}

define void @def_with_other() !prof !1 !kcfi_type !0 {
  ret void
}

define void @untyped() {
  ret void
}

declare !kcfi_type !0 void @decl()

!0 = !{i32 12345678}
!1 = !{!"function_entry_count", i64 1}
