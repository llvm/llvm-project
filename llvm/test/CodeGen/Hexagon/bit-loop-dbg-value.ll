; RUN: llc -mtriple=hexagon < %s | FileCheck %s

; The loop stores the four halfwords of v and then sets v = get(i + 1).
; HexagonLoopRescheduling must make the same decision with and without the
; #dbg_value of the call result in the loop.

; CHECK-LABEL: foo:
; CHECK: call get
; CHECK: memh(r{{[0-9]+}}+#6) = r{{[0-9]+}}{{$}}
; CHECK: r{{[0-9]+}} = lsr(r{{[0-9]+}},#16)

define void @foo(i16 zeroext %n, ptr %p16) !dbg !5 {
entry:
  %call = tail call i64 @get(i32 0), !dbg !10
  %conv = zext i16 %n to i32
  %cmp33.not = icmp eq i16 %n, 0, !dbg !10
  br i1 %cmp33.not, label %for.cond.cleanup, label %for.body.preheader, !dbg !10

for.body.preheader:
  %extract29 = lshr i64 %call, 48, !dbg !10
  %extract.t30 = trunc nuw i64 %extract29 to i16, !dbg !10
  %extract25 = lshr i64 %call, 32, !dbg !10
  %extract.t26 = trunc i64 %extract25 to i16, !dbg !10
  %extract = lshr i64 %call, 16, !dbg !10
  %extract.t22 = trunc i64 %extract to i16, !dbg !10
  %extract.t = trunc i64 %call to i16, !dbg !10
  br label %for.body, !dbg !10

for.cond.cleanup:
  ret void, !dbg !10

for.body:
  %p16.addr.039 = phi ptr [ %add.ptr, %for.body ], [ %p16, %for.body.preheader ]
  %v.0.off4838 = phi i16 [ %extract.t32, %for.body ], [ %extract.t30, %for.body.preheader ]
  %v.0.off3237 = phi i16 [ %extract.t28, %for.body ], [ %extract.t26, %for.body.preheader ]
  %v.0.off1636 = phi i16 [ %extract.t24, %for.body ], [ %extract.t22, %for.body.preheader ]
  %v.0.off035 = phi i16 [ %extract.t21, %for.body ], [ %extract.t, %for.body.preheader ]
  %i.034 = phi i32 [ %add, %for.body ], [ 0, %for.body.preheader ]
  store i16 %v.0.off035, ptr %p16.addr.039, align 2, !dbg !10
  %arrayidx6 = getelementptr inbounds nuw i8, ptr %p16.addr.039, i32 2, !dbg !10
  store i16 %v.0.off1636, ptr %arrayidx6, align 2, !dbg !10
  %arrayidx8 = getelementptr inbounds nuw i8, ptr %p16.addr.039, i32 4, !dbg !10
  store i16 %v.0.off3237, ptr %arrayidx8, align 2, !dbg !10
  %arrayidx10 = getelementptr inbounds nuw i8, ptr %p16.addr.039, i32 6, !dbg !10
  store i16 %v.0.off4838, ptr %arrayidx10, align 2, !dbg !10
  %add.ptr = getelementptr inbounds nuw i8, ptr %p16.addr.039, i32 8, !dbg !10
  %add = add nuw nsw i32 %i.034, 1, !dbg !10
  %call11 = tail call i64 @get(i32 %add), !dbg !10
    #dbg_value(i64 %call11, !9, !DIExpression(), !10)
  %extract.t21 = trunc i64 %call11 to i16, !dbg !10
  %extract23 = lshr i64 %call11, 16, !dbg !10
  %extract.t24 = trunc i64 %extract23 to i16, !dbg !10
  %extract27 = lshr i64 %call11, 32, !dbg !10
  %extract.t28 = trunc i64 %extract27 to i16, !dbg !10
  %extract31 = lshr i64 %call11, 48, !dbg !10
  %extract.t32 = trunc nuw i64 %extract31 to i16, !dbg !10
  %exitcond.not = icmp eq i32 %add, %conv, !dbg !10
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body, !dbg !10
}

declare i64 @get(i32)

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "t.c", directory: "/")
!2 = !{i32 7, !"Dwarf Version", i32 5}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !{}
!5 = distinct !DISubprogram(name: "foo", scope: !1, file: !1, line: 1, type: !6, scopeLine: 1, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !4)
!6 = !DISubroutineType(types: !7)
!7 = !{null}
!8 = !DIBasicType(name: "unsigned long long", size: 64, encoding: DW_ATE_unsigned)
!9 = !DILocalVariable(name: "v", scope: !5, file: !1, line: 2, type: !8)
!10 = !DILocation(line: 2, scope: !5)
