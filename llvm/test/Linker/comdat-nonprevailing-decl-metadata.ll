;; llvm-link links a variable definition as a declaration if the definition is
;; in a non-prevailing comdat and a linked global value refers to the
;; definition. Make sure that the declaration gets only the !dbg and !guid
;; attachments of the definition. The other metadata kinds are applicable to the
;; definition. They can refer to global values of the source module
;; (!associated), or they are not permitted on a declaration (!implicit.ref).

; RUN: rm -rf %t && split-file %s %t
; RUN: llvm-link -S %t/1.ll %t/2.ll -o - | FileCheck %s

;; A definition that llvm-link links keeps its metadata.
; CHECK-DAG: @def = global ptr null, !associated ![[T:[0-9]+]]{{$}}
; CHECK-DAG: ![[T]] = !{ptr @t}

;; llvm-link links these variables as declarations.
; CHECK-DAG: @assoc = external global ptr{{$}}
; CHECK-DAG: @ref = external global ptr{{$}}
; CHECK-DAG: @multi = external global ptr, !dbg ![[GVE:[0-9]+]], !guid ![[GUID:[0-9]+]]{{$}}
;; A function definition that llvm-link links as a declaration also has no
;; metadata.
; CHECK-DAG: declare void @fn(){{$}}

; CHECK-DAG: ![[GVE]] = !DIGlobalVariableExpression(var: ![[VAR:[0-9]+]], expr: !DIExpression())
; CHECK-DAG: ![[VAR]] = distinct !DIGlobalVariable(name: "multi",
; CHECK-DAG: ![[GUID]] = !{i64 1234}

;--- 1.ll
$c = comdat any

@c = global i32 0, comdat

;--- 2.ll
$c = comdat any

@c = global i32 0, comdat
@t = global i32 1
@def = global ptr null, !associated !0

@assoc = global ptr null, comdat($c), !associated !0
@ref = global ptr null, comdat($c), !implicit.ref !0
@multi = global ptr null, comdat($c), !dbg !3, !type !1, !guid !2, !custom !0

define void @fn() comdat($c) !type !1 {
  ret void
}

@refs = global [4 x ptr] [ptr @assoc, ptr @ref, ptr @multi, ptr @fn]

!llvm.dbg.cu = !{!5}
!llvm.module.flags = !{!8}

!0 = !{ptr @t}
!1 = !{i64 0, !"typeid"}
!2 = !{i64 1234}
!3 = !DIGlobalVariableExpression(var: !4, expr: !DIExpression())
!4 = distinct !DIGlobalVariable(name: "multi", scope: !5, file: !6, line: 1, type: !7, isLocal: false, isDefinition: true)
!5 = distinct !DICompileUnit(language: DW_LANG_C, file: !6, emissionKind: FullDebug, globals: !{!3})
!6 = !DIFile(filename: "2.c", directory: "/")
!7 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!8 = !{i32 2, !"Debug Info Version", i32 3}
