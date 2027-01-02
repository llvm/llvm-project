; RUN: not llc -mtriple=aarch64-pc-windows-msvc -basic-block-sections=all \
; RUN:   -filetype=obj %s -o %t.obj 2>&1 | FileCheck %s
; RUN: llc -mtriple=aarch64-pc-windows-msvc -basic-block-sections=none \
; RUN:   -filetype=obj %s -o %t.obj

; CHECK: LLVM ERROR: basic block sections are not supported for target aarch64-pc-windows-msvc

define void @f() {
  ret void
}
