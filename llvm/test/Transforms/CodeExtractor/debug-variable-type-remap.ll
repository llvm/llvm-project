; RUN: opt -passes=hotcoldsplit -hotcoldsplit-threshold=-1 -S < %s | FileCheck %s

; Check that the array bounds in the type of an extracted variable refer to the
; variables of the extracted function. "unused" is not described there, so its
; copy has no location. Of their flags, the copies keep only DIFlagArtificial.

target triple = "x86_64-unknown-linux-gnu"

declare void @sink(ptr, i64, i64) cold

define void @foo(ptr %arr, i64 %lb, i64 %ext, i1 %c) !dbg !5 {
entry:
  %unused = add i64 %lb, 1
    #dbg_value(i64 %lb, !10, !DIExpression(), !40)
    #dbg_value(i64 %ext, !11, !DIExpression(), !40)
    #dbg_value(i64 %unused, !12, !DIExpression(), !40)
    #dbg_declare(ptr %arr, !13, !DIExpression(), !40)
  br i1 %c, label %cold, label %exit

cold:
  call void @sink(ptr %arr, i64 %lb, i64 %ext)
  br label %exit

exit:
  ret void
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}

!0 = distinct !DICompileUnit(language: DW_LANG_C, file: !1)
!1 = !DIFile(filename: "test.c", directory: "")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !DISubroutineType(types: !4)
!4 = !{}
!5 = distinct !DISubprogram(name: "foo", scope: !1, file: !1, line: 1, type: !3, spFlags: DISPFlagDefinition, unit: !0)
!7 = !DIBasicType(name: "long", size: 64, encoding: DW_ATE_signed)

!10 = !DILocalVariable(name: "lb", scope: !5, file: !1, line: 2, type: !7, flags: DIFlagArtificial | DIFlagObjectPointer)
!11 = !DILocalVariable(name: "ext", scope: !5, file: !1, line: 2, type: !7, flags: DIFlagArtificial)
!12 = !DILocalVariable(name: "unused", scope: !5, file: !1, line: 2, type: !7, flags: DIFlagArtificial)
!13 = !DILocalVariable(name: "arr", scope: !5, file: !1, line: 2, type: !14)
!14 = !DICompositeType(tag: DW_TAG_array_type, baseType: !7, elements: !15)
!15 = !{!16, !17}
!16 = !DISubrange(count: !11, lowerBound: !10)
!17 = !DISubrange(count: !12)

!40 = !DILocation(line: 1, scope: !5)

; CHECK-LABEL: define void @foo(
; CHECK-SAME:    !dbg ![[FOO:[0-9]+]] {
; CHECK:         #dbg_declare(ptr %arr, ![[ARR:[0-9]+]],

; CHECK-LABEL: define internal void @foo.cold.1(
; CHECK-SAME:    !dbg ![[COLD:[0-9]+]]
; CHECK:         #dbg_declare(ptr %arr, ![[COLD_ARR:[0-9]+]],
; CHECK:         #dbg_value(i64 %lb, ![[COLD_LB:[0-9]+]],
; CHECK:         #dbg_value(i64 %ext, ![[COLD_EXT:[0-9]+]],
; CHECK-NOT:     #dbg_
; CHECK:         ret void

; The original function keeps its types.
; CHECK-DAG: ![[ARR]] = !DILocalVariable(name: "arr", scope: ![[FOO]], {{.*}}type: ![[ARR_TY:[0-9]+]])
; CHECK-DAG: ![[ARR_TY]] = !DICompositeType(tag: DW_TAG_array_type, {{.*}}elements: ![[DIMS:[0-9]+]])
; CHECK-DAG: ![[DIMS]] = !{![[DIM1:[0-9]+]], ![[DIM2:[0-9]+]]}
; CHECK-DAG: ![[DIM1]] = !DISubrange(count: ![[EXT:[0-9]+]], lowerBound: ![[LB:[0-9]+]])
; CHECK-DAG: ![[DIM2]] = !DISubrange(count: ![[UNUSED:[0-9]+]])
; CHECK-DAG: ![[LB]] = !DILocalVariable(name: "lb", scope: ![[FOO]],
; CHECK-DAG: ![[EXT]] = !DILocalVariable(name: "ext", scope: ![[FOO]],
; CHECK-DAG: ![[UNUSED]] = !DILocalVariable(name: "unused", scope: ![[FOO]],

; CHECK-DAG: ![[COLD_ARR]] = !DILocalVariable(name: "arr", scope: ![[COLD]], {{.*}}type: ![[COLD_ARR_TY:[0-9]+]])
; CHECK-DAG: ![[COLD_ARR_TY]] = !DICompositeType(tag: DW_TAG_array_type, {{.*}}elements: ![[COLD_DIMS:[0-9]+]])
; CHECK-DAG: ![[COLD_DIMS]] = !{![[COLD_DIM1:[0-9]+]], ![[COLD_DIM2:[0-9]+]]}
; CHECK-DAG: ![[COLD_DIM1]] = !DISubrange(count: ![[COLD_EXT]], lowerBound: ![[COLD_LB]])
; CHECK-DAG: ![[COLD_DIM2]] = !DISubrange(count: ![[COLD_UNUSED:[0-9]+]])
; CHECK-DAG: ![[COLD_LB]] = !DILocalVariable(name: "lb", scope: ![[COLD]], file: !{{[0-9]+}}, line: 2, type: !{{[0-9]+}}, flags: DIFlagArtificial)
; CHECK-DAG: ![[COLD_EXT]] = !DILocalVariable(name: "ext", scope: ![[COLD]], {{.*}}flags: DIFlagArtificial)
; CHECK-DAG: ![[COLD_UNUSED]] = !DILocalVariable(name: "unused", scope: ![[COLD]], {{.*}}flags: DIFlagArtificial)
