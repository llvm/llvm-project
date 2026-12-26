; In this test, regular LTO links variable definitions as declarations. Make
; sure that these declarations do not get the metadata of the definitions. This
; metadata can refer to global values that regular LTO does not link.
;
; @s is not prevailing. Thus, the local members of its COMDAT become
; available_externally. @llvm.compiler.used continues to refer to them, and
; regular LTO links them as declarations. The records that AddressSanitizer
; emits for global variables on COFF have the same structure. @w is a
; non-prevailing weak definition, and @k refers to @w.
;
; RUN: llvm-as %s -o %t.bc
; RUN: llvm-lto2 run %t.bc --save-temps -o %t.out \
; RUN:   -r=%t.bc,s, \
; RUN:   -r=%t.bc,w, \
; RUN:   -r=%t.bc,k,px
; RUN: llvm-dis %t.out.0.0.preopt.bc -o - | FileCheck %s
;
; clang -flto=full emits a module with a summary. With a summary, regular LTO
; links the module after it knows the liveness of the symbols. In this
; configuration, the declarations have a GUID.
; RUN: opt -module-summary %s -o %t.summary.bc
; RUN: llvm-lto2 run %t.summary.bc --save-temps -o %t.summary.out \
; RUN:   -r=%t.summary.bc,s, \
; RUN:   -r=%t.summary.bc,w, \
; RUN:   -r=%t.summary.bc,k,px
; RUN: llvm-dis %t.summary.out.0.0.preopt.bc -o - | FileCheck %s \
; RUN:   --check-prefix=SUMMARY
;
; CHECK:   @m = external dso_local global ptr{{$}}
; CHECK:   @m_other = external dso_local global ptr{{$}}
; CHECK:   @w = external global ptr{{$}}
;
; SUMMARY: @m = external dso_local global ptr, !guid ![[#]]{{$}}
; SUMMARY: @m_other = external dso_local global ptr, !guid ![[#]]{{$}}
; SUMMARY: @w = external global ptr, !guid ![[#]]{{$}}

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

$s = comdat any

@s = linkonce_odr constant i32 1, comdat
@t = private constant i32 2

@m = private global ptr @s, comdat($s), !associated !0
; This variable refers to a global value that regular LTO does not link.
@m_other = internal global ptr null, comdat($s), !associated !1
@llvm.compiler.used = appending global [2 x ptr] [ptr @m, ptr @m_other], section "llvm.metadata"

@w = weak global ptr null, !associated !0

define ptr @k() {
  ret ptr @w
}

; This flag makes opt -module-summary emit a regular LTO module.
!llvm.module.flags = !{!2}

!0 = !{ptr @s}
!1 = !{ptr @t}
!2 = !{i32 1, !"ThinLTO", i32 0}
