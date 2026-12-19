; RUN: llc -mcpu=mvp < %s -mattr=+memory-tagging | FileCheck %s

; Test that the memory-tagging feature is emitted into the target features
; section.

target triple = "wasm32-unknown-unknown"

define void @foo() {
  ret void
}

; CHECK-LABEL: .custom_section.target_features
; CHECK-NEXT: .int8 1
; CHECK-NEXT: .int8 43
; CHECK-NEXT: .int8 14
; CHECK-NEXT: .ascii "memory-tagging"
