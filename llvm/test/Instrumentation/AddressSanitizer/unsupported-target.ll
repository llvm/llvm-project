; Check that the pass reports an error for targets without an asan runtime.
; RUN: not opt -passes=asan -mtriple=x86_64-unknown-openbsd -disable-output %s 2>&1 | FileCheck -check-prefix=OPENBSD %s
; RUN: not opt -passes=asan -mtriple=wasm32-unknown-wasi -disable-output %s 2>&1 | FileCheck -check-prefix=WASI %s
; RUN: not opt -passes=asan -mtriple=x86_64-unknown-unknown -disable-output %s 2>&1 | FileCheck -check-prefix=UNKNOWN %s
; RUN: not opt -passes=asan -disable-output %s 2>&1 | FileCheck -check-prefix=NOTRIPLE %s

; OPENBSD: error: no address sanitizer runtime for target 'x86_64-unknown-openbsd'
; WASI: error: no address sanitizer runtime for target 'wasm32-unknown-wasi'
; UNKNOWN: error: no address sanitizer runtime for target 'x86_64-unknown-unknown'
; NOTRIPLE: error: no address sanitizer runtime for target ''

define i32 @load(ptr %p) sanitize_address {
  %v = load i32, ptr %p
  ret i32 %v
}
