; RUN: opt < %s -passes=loop-rotate -pass-remarks-missed=loop-rotate -disable-output 2>&1 | FileCheck %s --implicit-check-not=remark
; RUN: opt < %s -passes=loop-rotate -pass-remarks-output=%t.yaml -disable-output
; RUN: FileCheck %s --check-prefix=YAML --input-file=%t.yaml
; RUN: opt < %s -passes=loop-rotate -S > %t.off.ll
; RUN: opt < %s -passes=loop-rotate -pass-remarks-missed=loop-rotate -S 2>/dev/null > %t.on.ll
; RUN: cmp %t.off.ll %t.on.ll

; The value in the remark rotates every loop; one less leaves the loops with
; the larger tests unrotated.
; RUN: opt < %s -passes=loop-rotate -rotation-max-header-size=19 -pass-remarks-missed=loop-rotate -disable-output 2>&1 | count 0
; RUN: opt < %s -passes=loop-rotate -rotation-max-header-size=18 -pass-remarks-missed=loop-rotate -disable-output 2>&1 | FileCheck %s --check-prefix=SHORT
; RUN: opt < %s -passes=loop-rotate -rotation-max-header-size=19 -S | FileCheck %s --check-prefix=ROT

; A test of 19 instructions is over the default limit of 16. The remark is at
; the branch that tests the loop condition (line 5), not at the loop metadata
; (line 3).
; CHECK: remark: header.c:5:3: loop not rotated: header too large (HeaderSize=19, Limit=16); -rotation-max-header-size=19 would allow it
; A loop made with goto has no loop metadata; the remark is still at its test.
; CHECK: remark: header.c:25:3: loop not rotated: header too large (HeaderSize=19, Limit=16); -rotation-max-header-size=19 would allow it
; A test with no location falls back to the loop's location.
; CHECK: remark: header.c:33:1: loop not rotated: header too large (HeaderSize=19, Limit=16); -rotation-max-header-size=19 would allow it
; SHORT: remark: header.c:5:3: loop not rotated: header too large (HeaderSize=19, Limit=18); -rotation-max-header-size=19 would allow it
; SHORT: remark: header.c:25:3: loop not rotated: header too large (HeaderSize=19, Limit=18); -rotation-max-header-size=19 would allow it
; SHORT: remark: header.c:33:1: loop not rotated: header too large (HeaderSize=19, Limit=18); -rotation-max-header-size=19 would allow it

; YAML:      --- !Missed
; YAML-NEXT: Pass:            loop-rotate
; YAML-NEXT: Name:            HeaderTooLarge
; YAML-NEXT: DebugLoc:        { File: header.c, Line: 5, Column: 3 }
; YAML-NEXT: Function:        big
; YAML-NEXT: Args:
; YAML-NEXT:   - String:          'loop not rotated: header too large (HeaderSize='
; YAML-NEXT:   - HeaderSize:      '19'
; YAML-NEXT:   - String:          ', Limit='
; YAML-NEXT:   - Limit:           '16'
; YAML-NEXT:   - String:          '); -rotation-max-header-size='
; YAML-NEXT:   - Needed:          '19'
; YAML-NEXT:   - String:          ' would allow it'
; YAML-NEXT: ...

; @small is within the limit, so it is rotated without a remark.
; ROT-LABEL: define void @big(
; ROT: loop.fin:
; ROT: icmp eq i32 %a17, %end

declare void @use(i32)

define void @big(ptr %p, i32 %end) !dbg !6 {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop.fin ]
  %a1 = add i32 %i, 1
  %a2 = add i32 %a1, 2
  %a3 = add i32 %a2, 3
  %a4 = add i32 %a3, 4
  %a5 = add i32 %a4, 5
  %a6 = add i32 %a5, 6
  %a7 = add i32 %a6, 7
  %a8 = add i32 %a7, 8
  %a9 = add i32 %a8, 9
  %a10 = add i32 %a9, 10
  %a11 = add i32 %a10, 11
  %a12 = add i32 %a11, 12
  %a13 = add i32 %a12, 13
  %a14 = add i32 %a13, 14
  %a15 = add i32 %a14, 15
  %a16 = add i32 %a15, 16
  %a17 = add i32 %a16, 17
  %cond = icmp eq i32 %a17, %end
  br i1 %cond, label %exit, label %loop.fin, !dbg !8

loop.fin:
  call void @use(i32 %i), !dbg !9
  %next = add i32 %i, 1
  br label %loop, !llvm.loop !10

exit:
  ret void
}

define void @goto_loop(i32 %end) !dbg !12 {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop.fin ]
  %a1 = add i32 %i, 1, !dbg !13
  %a2 = add i32 %a1, 2
  %a3 = add i32 %a2, 3
  %a4 = add i32 %a3, 4
  %a5 = add i32 %a4, 5
  %a6 = add i32 %a5, 6
  %a7 = add i32 %a6, 7
  %a8 = add i32 %a7, 8
  %a9 = add i32 %a8, 9
  %a10 = add i32 %a9, 10
  %a11 = add i32 %a10, 11
  %a12 = add i32 %a11, 12
  %a13 = add i32 %a12, 13
  %a14 = add i32 %a13, 14
  %a15 = add i32 %a14, 15
  %a16 = add i32 %a15, 16
  %a17 = add i32 %a16, 17
  %cond = icmp eq i32 %a17, %end
  br i1 %cond, label %exit, label %loop.fin, !dbg !14

loop.fin:
  call void @use(i32 %i)
  %next = add i32 %i, 1
  br label %loop

exit:
  ret void
}

define void @no_test_loc(i32 %end) !dbg !16 {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop.fin ]
  %a1 = add i32 %i, 1
  %a2 = add i32 %a1, 2
  %a3 = add i32 %a2, 3
  %a4 = add i32 %a3, 4
  %a5 = add i32 %a4, 5
  %a6 = add i32 %a5, 6
  %a7 = add i32 %a6, 7
  %a8 = add i32 %a7, 8
  %a9 = add i32 %a8, 9
  %a10 = add i32 %a9, 10
  %a11 = add i32 %a10, 11
  %a12 = add i32 %a11, 12
  %a13 = add i32 %a12, 13
  %a14 = add i32 %a13, 14
  %a15 = add i32 %a14, 15
  %a16 = add i32 %a15, 16
  %a17 = add i32 %a16, 17
  %cond = icmp eq i32 %a17, %end
  br i1 %cond, label %exit, label %loop.fin

loop.fin:
  call void @use(i32 %i)
  %next = add i32 %i, 1
  br label %loop, !llvm.loop !17

exit:
  ret void
}

define void @small(i32 %end) !dbg !19 {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop.fin ]
  %cond = icmp eq i32 %i, %end
  br i1 %cond, label %exit, label %loop.fin, !dbg !20

loop.fin:
  call void @use(i32 %i)
  %next = add i32 %i, 1
  br label %loop, !llvm.loop !21

exit:
  ret void
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, producer: "clang", isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "header.c", directory: "/")
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !5)
!5 = !{}
!6 = distinct !DISubprogram(name: "big", scope: !1, file: !1, line: 1, type: !4, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
!8 = !DILocation(line: 5, column: 3, scope: !6)
!9 = !DILocation(line: 6, column: 3, scope: !6)
!10 = distinct !{!10, !11}
!11 = !DILocation(line: 3, column: 1, scope: !6)
!12 = distinct !DISubprogram(name: "goto_loop", scope: !1, file: !1, line: 20, type: !4, scopeLine: 20, spFlags: DISPFlagDefinition, unit: !0)
!13 = !DILocation(line: 22, column: 3, scope: !12)
!14 = !DILocation(line: 25, column: 3, scope: !12)
!16 = distinct !DISubprogram(name: "no_test_loc", scope: !1, file: !1, line: 30, type: !4, scopeLine: 30, spFlags: DISPFlagDefinition, unit: !0)
!17 = distinct !{!17, !18}
!18 = !DILocation(line: 33, column: 1, scope: !16)
!19 = distinct !DISubprogram(name: "small", scope: !1, file: !1, line: 40, type: !4, scopeLine: 40, spFlags: DISPFlagDefinition, unit: !0)
!20 = !DILocation(line: 41, column: 3, scope: !19)
!21 = distinct !{!21, !22}
!22 = !DILocation(line: 42, column: 1, scope: !19)
