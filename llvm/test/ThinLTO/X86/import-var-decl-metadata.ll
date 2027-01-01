;; An imported function refers to a variable that ThinLTO does not import.
;; This variable gets a declaration in the importing module. Make sure that the
;; declaration gets only the !dbg and !guid attachments of the definition. The
;; other metadata kinds are applicable to the definition, and they can refer to
;; global values of the exporting module.

; RUN: rm -rf %t && split-file %s %t
; RUN: opt -module-summary %t/main.ll -o %t/main.bc
; RUN: opt -module-summary %t/lib.ll -o %t/lib.bc
; RUN: llvm-lto2 run %t/main.bc %t/lib.bc -o %t/out -save-temps \
; RUN:   -r=%t/main.bc,main,plx -r=%t/main.bc,f,l \
; RUN:   -r=%t/lib.bc,f,plx -r=%t/lib.bc,v,plx -r=%t/lib.bc,x,plx
; RUN: llvm-dis %t/out.1.3.import.bc -o - | FileCheck %s

; CHECK: @v = external global ptr, !guid ![[#]]{{$}}
;; The static local variable of the imported function keeps its location.
; CHECK: @p.llvm.[[#]] = external hidden global ptr, !dbg ![[P:[0-9]+]], !guid ![[#]]{{$}}
; CHECK: define available_externally ptr @f()
; CHECK-DAG: ![[P]] = !DIGlobalVariableExpression(var: ![[PVAR:[0-9]+]], expr: !DIExpression())
; CHECK-DAG: ![[PVAR]] = distinct !DIGlobalVariable(name: "p", scope: ![[F:[0-9]+]],
; CHECK-DAG: ![[F]] = distinct !DISubprogram(name: "f",

;--- main.ll
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

declare ptr @f()

define ptr @main() {
  %r = call ptr @f()
  ret ptr %r
}

;--- lib.ll
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@x = global i32 5
;; ThinLTO does not import @v. Its address escapes, and its initializer refers
;; to a global value.
@v = global ptr @f, !associated !0, !type !1
;; @p is a static local variable of @f. ThinLTO also does not import @p. @f
;; reads and writes @p, and the initializer of @p refers to a global value.
@p = internal global ptr @x, !dbg !2, !associated !0

define ptr @f() !dbg !4 {
  %n = load ptr, ptr @p
  %next = getelementptr i32, ptr %n, i64 1
  store ptr %next, ptr @p
  ret ptr @v
}

!llvm.dbg.cu = !{!5}
!llvm.module.flags = !{!10}

!0 = !{ptr @x}
!1 = !{i64 0, !"typeid"}
!2 = !DIGlobalVariableExpression(var: !3, expr: !DIExpression())
!3 = distinct !DIGlobalVariable(name: "p", scope: !4, file: !6, line: 2, type: !9, isLocal: true, isDefinition: true)
!4 = distinct !DISubprogram(name: "f", scope: !6, file: !6, line: 1, type: !7, spFlags: DISPFlagDefinition, unit: !5, retainedNodes: !{!2})
!5 = distinct !DICompileUnit(language: DW_LANG_C, file: !6, emissionKind: FullDebug)
!6 = !DIFile(filename: "lib.c", directory: "/")
!7 = !DISubroutineType(types: !8)
!8 = !{null}
!9 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!10 = !{i32 2, !"Debug Info Version", i32 3}
