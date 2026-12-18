; The merged functions keep the original subprograms, along with their local
; variables, and each thunk gets a new subprogram of the same name. Calls to the
; thunks from the same module have call-site entries naming the original
; functions.

; RUN: opt -mtriple=arm64-apple-darwin -S --passes=global-merge-func %s | FileCheck %s
; RUN: llc -mtriple=arm64-apple-darwin -enable-global-merge-func=true -filetype=obj < %s | llvm-dwarfdump --debug-info - | FileCheck %s --check-prefix=DWARF

; CHECK: define internal i32 @f1.Tgm({{.*}} !dbg [[F1_BODY_SP:![0-9]+]]
; CHECK: define i32 @f1(i32 %a) !dbg [[F1_THUNK_SP:![0-9]+]]
; CHECK-NEXT: tail call i32 @f1.Tgm(i32 %a, ptr @g1){{.*}}, !dbg [[F1_LOC:![0-9]+]]
; CHECK-NEXT: ret i32 %1, !dbg [[F1_LOC]]

; CHECK: define internal i32 @f2.Tgm({{.*}} !dbg [[F2_BODY_SP:![0-9]+]]
; CHECK: define i32 @f2(i32 %a) !dbg [[F2_THUNK_SP:![0-9]+]]
; CHECK-NEXT: tail call i32 @f2.Tgm(i32 %a, ptr @g2){{.*}}, !dbg [[F2_LOC:![0-9]+]]
; CHECK-NEXT: ret i32 %1, !dbg [[F2_LOC]]

; CHECK-DAG: [[F1_BODY_SP]] = distinct !DISubprogram(name: "f1",
; CHECK-DAG: [[F1_THUNK_SP]] = distinct !DISubprogram(name: "f1",
; CHECK-DAG: [[F1_LOC]] = !DILocation(line: 1, scope: [[F1_THUNK_SP]])
; CHECK-DAG: [[F2_BODY_SP]] = distinct !DISubprogram(name: "f2",
; CHECK-DAG: [[F2_THUNK_SP]] = distinct !DISubprogram(name: "f2",
; CHECK-DAG: [[F2_LOC]] = !DILocation(line: 5, scope: [[F2_THUNK_SP]])

; DWARF:      DW_AT_name ("caller")
; DWARF:      DW_TAG_call_site
; DWARF-NEXT:   DW_AT_call_origin ({{0x[0-9a-f]+}} "f1")
; DWARF:      DW_TAG_call_site
; DWARF-NEXT:   DW_AT_call_origin ({{0x[0-9a-f]+}} "f2")

@g = external local_unnamed_addr global [0 x i32], align 4
@g1 = external global i32, align 4
@g2 = external global i32, align 4

define i32 @f1(i32 %a) !dbg !4 {
entry:
  %idxprom = sext i32 %a to i64
  %arrayidx = getelementptr inbounds [0 x i32], ptr @g, i64 0, i64 %idxprom
  %0 = load i32, ptr %arrayidx, align 4
  %1 = load volatile i32, ptr @g1, align 4
  %mul = mul nsw i32 %1, %0
  %add = add nsw i32 %mul, 1
  ret i32 %add
}

define i32 @f2(i32 %a) !dbg !7 {
entry:
  %idxprom = sext i32 %a to i64
  %arrayidx = getelementptr inbounds [0 x i32], ptr @g, i64 0, i64 %idxprom
  %0 = load i32, ptr %arrayidx, align 4
  %1 = load volatile i32, ptr @g2, align 4
  %mul = mul nsw i32 %1, %0
  %add = add nsw i32 %mul, 1
  ret i32 %add
}

define void @caller() !dbg !10 {
entry:
  %0 = call i32 @f1(i32 0), !dbg !11
  %1 = call i32 @f2(i32 0), !dbg !11
  ret void
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, emissionKind: FullDebug)
!1 = !DIFile(filename: "merge.c", directory: "/")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !DISubroutineType(types: null)
!4 = distinct !DISubprogram(name: "f1", type: !3, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0, retainedNodes: !5)
!5 = !{!6}
!6 = !DILocalVariable(name: "a", scope: !4)
!7 = distinct !DISubprogram(name: "f2", type: !3, scopeLine: 5, spFlags: DISPFlagDefinition, unit: !0, retainedNodes: !8)
!8 = !{!9}
!9 = !DILocalVariable(name: "a", scope: !7)
!10 = distinct !DISubprogram(name: "caller", type: !3, flags: DIFlagAllCallsDescribed, spFlags: DISPFlagDefinition, unit: !0)
!11 = !DILocation(line: 0, scope: !10)
