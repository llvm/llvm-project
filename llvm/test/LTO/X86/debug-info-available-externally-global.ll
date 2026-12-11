; A native object supplies @x. Keep both !dbg attachments on the
; available_externally definition.
; RUN: llvm-as %s -o %t.a.bc
; RUN: sed 's/a.cpp/b.cpp/g; s/@ref_a/@ref_b/g' %s | llvm-as -o %t.b.bc
; RUN: llvm-lto2 run -save-temps -o %t.o %t.a.bc %t.b.bc \
; RUN:   -r=%t.a.bc,x,lx -r=%t.a.bc,ref_a,plx -r=%t.b.bc,x,lx -r=%t.b.bc,ref_b,plx
; RUN: llvm-dis %t.o.0.0.preopt.bc -o - | FileCheck %s

; CHECK: @x = available_externally {{.*}}global i32 7, !dbg ![[A:[0-9]+]], !dbg ![[B:[0-9]+]]{{$}}
; CHECK-DAG: ![[A]] = !DIGlobalVariableExpression(var: ![[AV:[0-9]+]],
; CHECK-DAG: ![[B]] = !DIGlobalVariableExpression(var: ![[BV:[0-9]+]],
; CHECK-DAG: ![[AV]] = distinct !DIGlobalVariable(name: "x", {{.*}}file: ![[AF:[0-9]+]],
; CHECK-DAG: ![[BV]] = distinct !DIGlobalVariable(name: "x", {{.*}}file: ![[BF:[0-9]+]],
; CHECK-DAG: ![[AF]] = !DIFile(filename: "a.cpp",
; CHECK-DAG: ![[BF]] = !DIFile(filename: "b.cpp",

target datalayout = "e-p:64:64"
target triple = "x86_64-unknown-linux-gnu"

@ref_a = global ptr @x
@x = linkonce_odr global i32 7, !dbg !0

!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!5}
!0 = !DIGlobalVariableExpression(var: !1, expr: !DIExpression())
!1 = distinct !DIGlobalVariable(name: "x", scope: !2, file: !3, type: !4, isLocal: false, isDefinition: true)
!2 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !3, runtimeVersion: 0, emissionKind: FullDebug, globals: !{!0})
!3 = !DIFile(filename: "a.cpp", directory: "/")
!4 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!5 = !{i32 2, !"Debug Info Version", i32 3}
