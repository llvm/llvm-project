; RUN: not llc -mtriple=armv7-unknown-linux-gnueabi -relocation-model=pic -pic-data-is-text-relative=false -o - %s 2>&1 | FileCheck %s

@tlsvar = external thread_local global i32

define ptr @tlsvar_addr() {
entry:
  ret ptr @tlsvar
}

; CHECK: LLVM ERROR: ARM static-base PIC data is not supported with native TLS
