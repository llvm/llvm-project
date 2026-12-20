; RUN: split-file %s %t

; Non-A-profile and pre-ARMv7 / non-Thumb-2 UEFI COFF subtargets must fail
; cleanly rather than hitting backend assertions in __chkstk or longjmp.
; RUN: not llc -mtriple=thumbv6m-unknown-uefi -filetype=null %t/vla.ll 2>&1 \
; RUN:   | FileCheck %s --check-prefix=SUBTARGET
; RUN: not llc -mtriple=thumbv7m-unknown-uefi -filetype=null %t/vla.ll 2>&1 \
; RUN:   | FileCheck %s --check-prefix=SUBTARGET
; RUN: not llc -mtriple=armv7em-unknown-uefi -filetype=null %t/vla.ll 2>&1 \
; RUN:   | FileCheck %s --check-prefix=SUBTARGET
; RUN: not llc -mtriple=thumbv8m.base-unknown-uefi -filetype=null %t/vla.ll 2>&1 \
; RUN:   | FileCheck %s --check-prefix=SUBTARGET
; RUN: not llc -mtriple=thumbv8m.base-unknown-uefi -mcpu=cortex-m23 -filetype=null %t/vla.ll 2>&1 \
; RUN:   | FileCheck %s --check-prefix=SUBTARGET
; RUN: not llc -mtriple=thumbv7r-unknown-uefi -filetype=null %t/vla.ll 2>&1 \
; RUN:   | FileCheck %s --check-prefix=SUBTARGET
; RUN: not llc -mtriple=thumbv5-unknown-uefi -filetype=null %t/vla.ll 2>&1 \
; RUN:   | FileCheck %s --check-prefix=SUBTARGET

; Native TLS on ARM UEFI COFF must report a fatal error instead of falling
; through to the ELF assertion, while -emulated-tls remains supported.
; RUN: not llc -mtriple=thumbv7-unknown-uefi -filetype=null %t/tls.ll 2>&1 \
; RUN:   | FileCheck %s --check-prefix=TLS
; RUN: llc -mtriple=thumbv7-unknown-uefi -emulated-tls -verify-machineinstrs -o - %t/tls.ll \
; RUN:   | FileCheck %s --check-prefix=EMUTLS

; SUBTARGET: LLVM ERROR: ARM UEFI COFF targets require an ARMv7-A or newer Thumb-2 subtarget
; TLS: LLVM ERROR: TLS is not supported for ARM UEFI
; EMUTLS-LABEL: get_tls:
; EMUTLS: bl __emutls_get_address

;--- vla.ll
declare void @use(ptr)

define void @vla_fn(i32 %n) {
entry:
  %p = alloca i8, i32 %n, align 4
  call void @use(ptr %p)
  ret void
}

;--- tls.ll
@tls_var = thread_local global i32 0, align 4

define ptr @get_tls() {
entry:
  ret ptr @tls_var
}
