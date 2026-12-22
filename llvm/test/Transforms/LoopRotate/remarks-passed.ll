; RUN: opt < %s -passes=loop-rotate -pass-remarks=loop-rotate -disable-output 2>&1 | FileCheck %s --implicit-check-not=remark
; RUN: opt < %s -passes=loop-rotate -pass-remarks-output=%t.yaml -disable-output
; RUN: FileCheck %s --check-prefix=YAML --input-file=%t.yaml
; RUN: opt < %s -passes=loop-rotate -S > %t.off.ll
; RUN: opt < %s -passes=loop-rotate -pass-remarks=loop-rotate -S 2>/dev/null > %t.on.ll
; RUN: cmp %t.off.ll %t.on.ll
; RUN: opt < %s -passes=loop-rotate -pass-remarks-missed=loop-rotate -disable-output 2>&1 | count 0

; CHECK: remark: rot.c:5:3: loop rotated

; YAML:      --- !Passed
; YAML-NEXT: Pass:            loop-rotate
; YAML-NEXT: Name:            Rotated
; YAML-NEXT: DebugLoc:        { File: rot.c, Line: 5, Column: 3 }
; YAML-NEXT: Function:        rotated
; YAML-NEXT: Args:
; YAML-NEXT:   - String:          loop rotated
; YAML-NEXT:   - String:          '; its test now runs at the end of each iteration'
; YAML-NEXT: ...

declare void @use(i32)

define void @rotated(i32 %end) !dbg !6 {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop.fin ]
  %cond = icmp eq i32 %i, %end
  br i1 %cond, label %exit, label %loop.fin, !dbg !8

loop.fin:
  call void @use(i32 %i)
  %next = add i32 %i, 1
  br label %loop, !llvm.loop !10

exit:
  ret void
}

define void @already_rotated(i32 %end) !dbg !12 {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
  call void @use(i32 %i)
  %next = add i32 %i, 1
  %cond = icmp eq i32 %next, %end
  br i1 %cond, label %exit, label %loop, !dbg !13

exit:
  ret void
}

define void @one_block(i32 %end) !dbg !15 {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
  %next = add i32 %i, 1
  %cond = icmp eq i32 %next, %end
  br i1 %cond, label %exit, label %loop, !dbg !16

exit:
  ret void
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, producer: "clang", isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "rot.c", directory: "/")
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !5)
!5 = !{}
!6 = distinct !DISubprogram(name: "rotated", scope: !1, file: !1, line: 1, type: !4, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
!8 = !DILocation(line: 5, column: 3, scope: !6)
!10 = distinct !{!10, !11}
!11 = !DILocation(line: 3, column: 1, scope: !6)
!12 = distinct !DISubprogram(name: "already_rotated", scope: !1, file: !1, line: 10, type: !4, scopeLine: 10, spFlags: DISPFlagDefinition, unit: !0)
!13 = !DILocation(line: 12, column: 3, scope: !12)
!15 = distinct !DISubprogram(name: "one_block", scope: !1, file: !1, line: 20, type: !4, scopeLine: 20, spFlags: DISPFlagDefinition, unit: !0)
!16 = !DILocation(line: 22, column: 3, scope: !15)
