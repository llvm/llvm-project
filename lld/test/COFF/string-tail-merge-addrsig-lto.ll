; REQUIRES: x86

;; This input has string literals with AddressSanitizer instrumentation for
;; COFF. Each literal and a redzone of zero bytes are in one global variable.
;; The global variable keeps the ??_C@ name and the COMDAT of the literal, but
;; it does not have unnamed_addr. Thus, the address-significance table contains
;; its symbol.
;;
;; The linker must not tail merge the sections of such global variables.
;; Without this rule, the linker puts the two empty literals at the same
;; address, in the redzone of the long literal. The linker continues to tail
;; merge the unnamed_addr literals of the same module. Do the test with a
;; native object file and with the object file that LTO makes.

; RUN: llc -filetype=obj -addrsig %s -o %t.obj
; RUN: llvm-readobj --addrsig %t.obj | FileCheck %s --check-prefix=TABLE
; RUN: lld-link %t.obj /out:%t.exe /entry:main /subsystem:console /map:%t.map
; RUN: FileCheck %s < %t.map
; RUN: lld-link %t.obj /out:%t.exe /entry:main /subsystem:console /map:%t.map /opt:noicf /opt:lldtailmerge
; RUN: FileCheck %s < %t.map

; RUN: llvm-as %s -o %t.bc
; RUN: lld-link %t.bc /out:%t.lto.exe /entry:main /subsystem:console /map:%t.lto.map
; RUN: FileCheck %s < %t.lto.map

; TABLE:      Addrsig [
; TABLE-NEXT:   Sym: ??_C@_0CA@CMHHIOJM@0123456789abcdef0123456789abcde?$AA@
; TABLE-NEXT:   Sym: ??_C@_00CNPNBAHC@?$AA@
; TABLE-NEXT:   Sym: ??_C@_11LOCGONAA@?$AA?$AA@
; TABLE-NEXT: ]

;; The 64-byte section and the two 32-byte sections are in sequence. The
;; linker puts "bar" in the tail of "foo bar".
; CHECK-DAG: 0002:00000000 ??_C@_0CA@CMHHIOJM@0123456789abcdef0123456789abcde?$AA@
; CHECK-DAG: 0002:00000040 ??_C@_00CNPNBAHC@?$AA@
; CHECK-DAG: 0002:00000060 ??_C@_11LOCGONAA@?$AA?$AA@
; CHECK-DAG: 0002:00000080 ??_C@_07MNJHOLHN@foo?5bar?$AA@
; CHECK-DAG: 0002:00000084 ??_C@_03FKLPEHGD@bar?$AA@

target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"

$"??_C@_0CA@CMHHIOJM@0123456789abcdef0123456789abcde?$AA@" = comdat any
$"??_C@_00CNPNBAHC@?$AA@" = comdat any
$"??_C@_11LOCGONAA@?$AA?$AA@" = comdat any
$"??_C@_07MNJHOLHN@foo?5bar?$AA@" = comdat any
$"??_C@_03FKLPEHGD@bar?$AA@" = comdat any

;; These are "0123456789abcdef0123456789abcde", "" and L"". Each literal has
;; its redzone.
@"??_C@_0CA@CMHHIOJM@0123456789abcdef0123456789abcde?$AA@" = linkonce_odr dso_local constant { [32 x i8], [32 x i8] } { [32 x i8] c"0123456789abcdef0123456789abcde\00", [32 x i8] zeroinitializer }, comdat, align 32
@"??_C@_00CNPNBAHC@?$AA@" = linkonce_odr dso_local constant { [1 x i8], [31 x i8] } zeroinitializer, comdat, align 32
@"??_C@_11LOCGONAA@?$AA?$AA@" = linkonce_odr dso_local constant { [1 x i16], [30 x i8] } zeroinitializer, comdat, align 32

;; These literals have no instrumentation.
@"??_C@_07MNJHOLHN@foo?5bar?$AA@" = linkonce_odr dso_local unnamed_addr constant [8 x i8] c"foo bar\00", comdat, align 1
@"??_C@_03FKLPEHGD@bar?$AA@" = linkonce_odr dso_local unnamed_addr constant [4 x i8] c"bar\00", comdat, align 1

;; AddressSanitizer adds each instrumented global variable to
;; llvm.compiler.used. As a result, LTO does not internalize these global
;; variables and does not add unnamed_addr to them. The volatile loads that
;; follow also make sure that LTO does not add unnamed_addr.
@llvm.compiler.used = appending global [3 x ptr] [ptr @"??_C@_0CA@CMHHIOJM@0123456789abcdef0123456789abcde?$AA@", ptr @"??_C@_00CNPNBAHC@?$AA@", ptr @"??_C@_11LOCGONAA@?$AA?$AA@"], section "llvm.metadata"

define dso_local i32 @main() nounwind {
  %a = load volatile i8, ptr @"??_C@_0CA@CMHHIOJM@0123456789abcdef0123456789abcde?$AA@"
  %b = load volatile i8, ptr @"??_C@_00CNPNBAHC@?$AA@"
  %c = load volatile i8, ptr @"??_C@_11LOCGONAA@?$AA?$AA@"
  %d = load volatile i8, ptr @"??_C@_07MNJHOLHN@foo?5bar?$AA@"
  %e = load volatile i8, ptr @"??_C@_03FKLPEHGD@bar?$AA@"
  %ab = add i8 %a, %b
  %cd = add i8 %c, %d
  %abcd = add i8 %ab, %cd
  %sum = add i8 %abcd, %e
  %r = zext i8 %sum to i32
  ret i32 %r
}
