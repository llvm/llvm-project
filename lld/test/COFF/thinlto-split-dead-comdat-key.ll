; REQUIRES: x86
;; @vt has type metadata. Thus ThinLTOBitcodeWriter moves it and @live to the
;; regular LTO module of the split LTO unit. @dead stays in the ThinLTO module
;; and refers to @vt. Thus the COMDAT gets the name vt.llvm.<module ID>, and its
;; key is a hidden alias of @vt with this name.
;;
;; The link exports only @live. Thus the alias is dead, and LTO does not link
;; it. LTO must remove the COMDAT from @vt and @live, because a COFF COMDAT must
;; have a definition of its key. Before the correction, the verifier stopped the
;; link with this message:
;;   COFF comdats must have a defined global value with the same name

; RUN: rm -rf %t && mkdir %t
; RUN: opt -thinlto-bc -thinlto-split-lto-unit -o %t/a.obj %s
; RUN: lld-link /nodefaultlib /noentry /dll /export:live,data /lldsavetemps \
; RUN:   /out:%t/a.dll %t/a.obj
; RUN: llvm-dis %t/a.dll.0.0.preopt.bc -o - | FileCheck %s
; RUN: llvm-readobj --coff-exports %t/a.dll | FileCheck %s --check-prefix=EXPORT

;; If @dead is live, the alias is live and the COMDAT stays.
; RUN: lld-link /nodefaultlib /noentry /dll /export:live,data /export:dead \
; RUN:   /lldsavetemps /out:%t/b.dll %t/a.obj
; RUN: llvm-dis %t/b.dll.0.0.preopt.bc -o - | FileCheck %s --check-prefix=LIVE

; CHECK-NOT:  = comdat
; CHECK:      @vt = internal constant [1 x ptr] zeroinitializer, !type !{{[0-9]+}}{{(, !guid ![0-9]+)?$}}
; CHECK-NEXT: @live = constant ptr @vt{{(, !guid ![0-9]+)?$}}
; CHECK-NOT:  alias

; EXPORT: Name: live

; LIVE: $vt.llvm.[[ID:[0-9a-f]+]] = comdat
; LIVE: @vt = internal constant [1 x ptr] zeroinitializer, comdat($vt.llvm.[[ID]])
; LIVE: @live = constant ptr @vt, comdat($vt.llvm.[[ID]])
; LIVE: @vt.llvm.[[ID]] = hidden alias [1 x ptr], ptr @vt

target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"

$vt = comdat nodeduplicate

@vt = internal constant [1 x ptr] zeroinitializer, comdat, !type !0
@live = constant ptr @vt, comdat($vt)

define ptr @dead() {
  ret ptr @vt
}

!0 = !{i64 0, !"typeid"}
