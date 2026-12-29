; REQUIRES: x86
;; The two object files define the COMDAT $vt. For a split LTO unit, this COMDAT
;; moves to the regular LTO module. The COMDAT has members with local linkage,
;; and only @llvm.compiler.used and @llvm.used refer to them. The ThinLTO module
;; of an object file must not have an undefined symbol for such a member. Only
;; the COMDAT of the same object file can define this symbol, and the linker
;; selects one COMDAT. The link gave this error:
;;   lld-link: error: <root>: undefined symbol: rec1.llvm.<module id>

; RUN: rm -rf %t && split-file %s %t
; RUN: opt -thinlto-bc -thinlto-split-lto-unit -o %t/a.obj %t/a.ll
; RUN: opt -thinlto-bc -thinlto-split-lto-unit -o %t/b.obj %t/b.ll
; RUN: llvm-nm %t/a.obj %t/b.obj | FileCheck %s --check-prefix=NM

; RUN: lld-link /nodefaultlib /entry:main /subsystem:console /opt:noref \
; RUN:   /out:%t/ab.exe /lldmap:%t/ab.map %t/a.obj %t/b.obj 2>&1 | count 0
; RUN: FileCheck %s --check-prefix=MAP < %t/ab.map
; RUN: lld-link /nodefaultlib /entry:main /subsystem:console /opt:noref \
; RUN:   /out:%t/ba.exe /lldmap:%t/ba.map %t/b.obj %t/a.obj 2>&1 | count 0
; RUN: FileCheck %s --check-prefix=MAP < %t/ba.map

; NM-NOT: rec{{[12]}}.llvm.

;; The image has one copy of each member.
; MAP:      {{ }}rec1
; MAP-NOT:  {{ }}rec1
; MAP:      {{ }}rec2
; MAP-NOT:  {{ }}rec{{[12]}}

;--- a.ll
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"

$vt = comdat any

@vt = linkonce_odr constant [1 x ptr] [ptr null], comdat, !type !0
@rec1 = private constant ptr @vt, section ".rec$a", comdat($vt)
@rec2 = internal constant ptr @vt, section ".rec$b", comdat($vt)
@llvm.compiler.used = appending global [1 x ptr] [ptr @rec1], section "llvm.metadata"
@llvm.used = appending global [1 x ptr] [ptr @rec2], section "llvm.metadata"

declare ptr @other()

define ptr @main() {
  %o = call ptr @other()
  ret ptr @vt
}

!0 = !{i64 0, !"typeid"}

;--- b.ll
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"

$vt = comdat any

@vt = linkonce_odr constant [1 x ptr] [ptr null], comdat, !type !0
@rec1 = private constant ptr @vt, section ".rec$a", comdat($vt)
@rec2 = internal constant ptr @vt, section ".rec$b", comdat($vt)
@llvm.compiler.used = appending global [1 x ptr] [ptr @rec1], section "llvm.metadata"
@llvm.used = appending global [1 x ptr] [ptr @rec2], section "llvm.metadata"

define ptr @other() {
  ret ptr @vt
}

!0 = !{i64 0, !"typeid"}
