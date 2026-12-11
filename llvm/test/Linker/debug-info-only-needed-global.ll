; Get the description of ns::x from llvm.dbg.cu.
; Keep the description of read()::y when only the inlined frame survives.
; RUN: split-file %s %t
; RUN: llvm-link -S %t/dst.ll %t/src.ll | FileCheck %s --check-prefixes=COMMON,FULL --implicit-check-not='!DISubprogram'
; RUN: sed 's/@requested/@frame/g' %t/dst.ll > %t/needed.ll
; RUN: llvm-link --only-needed -S %t/needed.ll %t/src.ll | FileCheck %s --check-prefixes=COMMON,NEEDED --implicit-check-not='define {{.*}}@read()'

; COMMON: @ns.x = linkonce_odr global i32 7, !dbg ![[X:[0-9]+]]{{$}}
; FULL: @read.y = linkonce_odr global i32 3{{$}}
; FULL-NOT: define
; NEEDED: @read.y = linkonce_odr global i32 3, !dbg ![[Y:[0-9]+]]{{$}}
; NEEDED: define linkonce_odr i32 @frame()
; NEEDED: load volatile i32, ptr @ns.x, {{.*}}!dbg ![[LOC:[0-9]+]]
; COMMON-DAG: ![[X]] = !DIGlobalVariableExpression(var: ![[XVAR:[0-9]+]],
; COMMON-DAG: ![[XVAR]] = distinct !DIGlobalVariable(name: "x", scope: ![[NS:[0-9]+]],
; COMMON-DAG: ![[NS]] = !DINamespace(name: "ns",
; COMMON-DAG: !DICompileUnit({{.*}}globals: ![[GLOBALS:[0-9]+]])
; COMMON-DAG: ![[GLOBALS]] = !{![[X]]}
; NEEDED-DAG: ![[Y]] = !DIGlobalVariableExpression(var: ![[YVAR:[0-9]+]],
; NEEDED-DAG: ![[YVAR]] = distinct !DIGlobalVariable(name: "y", scope: ![[SP:[0-9]+]],
; NEEDED-DAG: ![[SP]] = distinct !DISubprogram(name: "read", {{.*}}retainedNodes: ![[RETAINED:[0-9]+]])
; NEEDED-DAG: ![[RETAINED]] = !{![[Y]]}
; NEEDED-DAG: ![[LOC]] = !DILocation({{.*}}scope: ![[SP]], inlinedAt:

;--- dst.ll
@ns.x = linkonce_odr global i32 7
@read.y = linkonce_odr global i32 3
@addr = global [2 x ptr] [ptr @ns.x, ptr @read.y]
@entry = global ptr @requested
declare i32 @requested()

;--- src.ll
@ns.x = linkonce_odr global i32 7, !dbg !0
@read.y = linkonce_odr global i32 3, !dbg !13

define linkonce_odr i32 @read() !dbg !6 {
  %v = load volatile i32, ptr @ns.x, !dbg !8
  ret i32 %v, !dbg !8
}

define linkonce_odr i32 @frame() !dbg !9 {
  %v = load volatile i32, ptr @ns.x, !dbg !10
  ret i32 %v, !dbg !10
}

!llvm.dbg.cu = !{!3, !15}
!llvm.module.flags = !{!11}
!0 = !DIGlobalVariableExpression(var: !1, expr: !DIExpression())
!1 = distinct !DIGlobalVariable(name: "x", scope: !2, file: !4, line: 1, type: !5, isLocal: false, isDefinition: true)
!2 = !DINamespace(name: "ns", scope: null)
!3 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !4, runtimeVersion: 0, emissionKind: FullDebug, globals: !{!0})
!4 = !DIFile(filename: "globals.cpp", directory: "/")
!5 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!6 = distinct !DISubprogram(name: "read", scope: !16, file: !16, type: !7, spFlags: DISPFlagDefinition, unit: !15, retainedNodes: !{!13})
!7 = !DISubroutineType(types: !{!5})
!8 = !DILocation(line: 3, scope: !6)
!9 = distinct !DISubprogram(name: "frame", scope: !16, file: !16, type: !7, spFlags: DISPFlagDefinition, unit: !15)
!10 = !DILocation(line: 3, scope: !6, inlinedAt: !12)
!11 = !{i32 2, !"Debug Info Version", i32 3}
!12 = !DILocation(line: 5, scope: !9)
!13 = !DIGlobalVariableExpression(var: !14, expr: !DIExpression())
!14 = distinct !DIGlobalVariable(name: "y", scope: !6, file: !16, line: 2, type: !5, isLocal: false, isDefinition: true)
!15 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !16, runtimeVersion: 0, emissionKind: FullDebug)
!16 = !DIFile(filename: "src.cpp", directory: "/")
