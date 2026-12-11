; A full link keeps both descriptions of f()::x on the selected global.
; RUN: split-file %s %t
; Skip declaration !dbg (isDefinition: false) in either link order.
; RUN: llvm-link -S %t/a.ll %t/b.ll %t/decl.ll | FileCheck %s --check-prefixes=AB,BOTH
; RUN: sed 's/linkonce_odr //' %t/b.ll > %t/strong.ll
; RUN: llvm-link -S %t/decl.ll %t/a.ll %t/strong.ll | FileCheck %s --check-prefixes=BA,BOTH

; AB: @f.x = linkonce_odr global i32 7, !dbg ![[A:[0-9]+]], !dbg ![[B:[0-9]+]]{{$}}
; BA: @f.x = global i32 7, !dbg ![[B:[0-9]+]], !dbg ![[A:[0-9]+]]{{$}}
; BOTH-DAG: ![[A]] = !DIGlobalVariableExpression(var: ![[AV:[0-9]+]],
; BOTH-DAG: ![[B]] = !DIGlobalVariableExpression(var: ![[BV:[0-9]+]],
; BOTH-DAG: ![[AV]] = distinct !DIGlobalVariable(name: "x", scope: ![[AS:[0-9]+]], file: ![[AF:[0-9]+]],
; BOTH-DAG: ![[BV]] = distinct !DIGlobalVariable(name: "x", scope: ![[BS:[0-9]+]], file: ![[BF:[0-9]+]],
; BOTH-DAG: ![[AF]] = !DIFile(filename: "a.cpp",
; BOTH-DAG: ![[BF]] = !DIFile(filename: "b.cpp",
; AB-DAG: ![[BS]] = distinct !DISubprogram(name: "f", {{.*}}retainedNodes: ![[NODES:[0-9]+]])
; AB-DAG: ![[NODES]] = !{![[B]]}
; AB-DAG: !DILocation({{.*}}scope: ![[BS]], inlinedAt:
; BA-DAG: ![[AS]] = distinct !DISubprogram(name: "f", {{.*}}retainedNodes: ![[NODES:[0-9]+]])
; BA-DAG: ![[NODES]] = !{![[A]]}
; BA-DAG: !DILocation({{.*}}scope: ![[AS]], inlinedAt:

;--- a.ll
@f.x = linkonce_odr global i32 7, !dbg !0

define i32 @a() !dbg !8 {
  %v = load volatile i32, ptr @f.x, !dbg !9
  ret i32 %v
}

!llvm.dbg.cu = !{!3}
!llvm.module.flags = !{!7}
!0 = !DIGlobalVariableExpression(var: !1, expr: !DIExpression())
!1 = distinct !DIGlobalVariable(name: "x", scope: !2, file: !4, type: !5, isLocal: false, isDefinition: true)
!2 = distinct !DISubprogram(name: "f", scope: !4, file: !4, type: !6, spFlags: DISPFlagDefinition, unit: !3, retainedNodes: !{!0})
!3 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !4, runtimeVersion: 0, emissionKind: FullDebug)
!4 = !DIFile(filename: "a.cpp", directory: "/")
!5 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!6 = !DISubroutineType(types: !{!5})
!7 = !{i32 2, !"Debug Info Version", i32 3}
!8 = distinct !DISubprogram(name: "a", scope: !4, file: !4, type: !6, spFlags: DISPFlagDefinition, unit: !3)
!9 = !DILocation(line: 3, scope: !2, inlinedAt: !10)
!10 = distinct !DILocation(line: 1, scope: !8)

;--- b.ll
@f.x = linkonce_odr global i32 7, !dbg !0

define i32 @b() !dbg !8 {
  %v = load volatile i32, ptr @f.x, !dbg !9
  ret i32 %v
}

!llvm.dbg.cu = !{!3}
!llvm.module.flags = !{!7}
!0 = !DIGlobalVariableExpression(var: !1, expr: !DIExpression())
!1 = distinct !DIGlobalVariable(name: "x", scope: !2, file: !4, type: !5, isLocal: false, isDefinition: true)
!2 = distinct !DISubprogram(name: "f", scope: !4, file: !4, type: !6, spFlags: DISPFlagDefinition, unit: !3, retainedNodes: !{!0})
!3 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !4, runtimeVersion: 0, emissionKind: FullDebug)
!4 = !DIFile(filename: "b.cpp", directory: "/")
!5 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!6 = !DISubroutineType(types: !{!5})
!7 = !{i32 2, !"Debug Info Version", i32 3}
!8 = distinct !DISubprogram(name: "b", scope: !4, file: !4, type: !6, spFlags: DISPFlagDefinition, unit: !3)
!9 = !DILocation(line: 3, scope: !2, inlinedAt: !10)
!10 = distinct !DILocation(line: 1, scope: !8)

;--- decl.ll
@f.x = external global i32, !dbg !0
@decl_ref = global ptr @f.x

!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!5}
!0 = !DIGlobalVariableExpression(var: !1, expr: !DIExpression())
!1 = distinct !DIGlobalVariable(name: "x", scope: !2, file: !3, type: !4, isLocal: false, isDefinition: false)
!2 = distinct !DICompileUnit(language: DW_LANG_C, file: !3, runtimeVersion: 0, emissionKind: FullDebug, globals: !{!0})
!3 = !DIFile(filename: "decl.c", directory: "/")
!4 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!5 = !{i32 2, !"Debug Info Version", i32 3}
