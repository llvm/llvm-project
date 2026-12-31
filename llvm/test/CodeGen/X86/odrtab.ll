; REQUIRES: zlib
; RUN: llc < %s | FileCheck %s

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; Section flags select TypeLayout and standard ELF compression.
; CHECK: .section .llvm.odr,"0x2400800",@llvm_odrtab,unique,1
; CHECK-NEXT: .p2align 3
; CHECK-NEXT: .long 1
; CHECK-NEXT: .long 0
; CHECK-NEXT: .quad 98
; CHECK-NEXT: .quad 1
; CHECK-NEXT: .byte 0x78, 0x9c

!llvm.odrtab = !{!1, !2}
!1 = !{!"_ZTS3Foo", !"clang/test/CodeGenCXX/odrtab.cpp", i32 4, i32 -2127266288}
!2 = !{!"_Z3foov", !"clang/test/CodeGenCXX/odrtab.cpp", i32 9, i32 -295519573}
