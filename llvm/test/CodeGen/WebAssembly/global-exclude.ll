; RUN: llc < %s | FileCheck %s --check-prefix=ASM
; RUN: llc -filetype=obj < %s | obj2yaml | FileCheck %s
; RUN: llc < %s | llvm-mc -triple=wasm32-unknown-unknown -filetype=obj | obj2yaml | FileCheck %s

; A global with !exclude metadata and an explicit section is emitted into a
; custom section flagged WASM_SECTION_FLAG_EXCLUDE, so that linkers drop it.

target triple = "wasm32-unknown-unknown"

@hash = private constant [4 x i8] c"\01\02\03\04", section ".metadata", !exclude !0
@llvm.compiler.used = appending global [1 x ptr] [ptr @hash], section "llvm.metadata"

!0 = !{}

; ASM: .section .metadata,"e",@

; CHECK:        - Type:            CUSTOM
; CHECK-NEXT:     Name:            .metadata
; CHECK-NEXT:     Payload:         '01020304'
; CHECK-NEXT:   - Type:            CUSTOM
; CHECK-NEXT:     Name:            linking
; CHECK:          CustomSectionInfo:
; CHECK-NEXT:       - Index:           1
; CHECK-NEXT:         Flags:           [ EXCLUDE ]
