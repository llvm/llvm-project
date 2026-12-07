; RUN: opt %s -passes=inline-asm-prepare -S -o - | FileCheck %s

; After InlineAsmPrepare, a callbr with used outputs has an
; llvm.callbr.landingpad at the top of every successor, the default
; destination included, and each successor's only predecessor is the callbr's
; block. Nothing but the landingpads uses the callbr. ISel can then read every
; output at a successor's top and emit nothing after the asm, which is what
; lets INLINEASM_BR be a terminator.
;
; The checks are hand-written so that they state the invariant. They can be
; replaced by update_test_checks.py output once the pass implements it.

declare void @use(i32)

; The default destination has one predecessor, so it isn't split. Its uses of
; the output read the landingpad.
define i32 @test_default_dest_single_pred() {
; CHECK-LABEL: define i32 @test_default_dest_single_pred(
; CHECK:         [[R:%.*]] = callbr i32 asm "", "=r,!i"()
; CHECK-NEXT:            to label %[[FALLTHROUGH:.*]] [label %[[INDIRECT:.*]]]
; CHECK:       [[FALLTHROUGH]]:
; CHECK-NEXT:    [[LP:%.*]] = call i32 @llvm.callbr.landingpad.i32(i32 [[R]])
; CHECK-NEXT:    [[A:%.*]] = add i32 [[LP]], 1
; CHECK-NEXT:    ret i32 [[A]]
; CHECK:       [[INDIRECT]]:
; CHECK-NEXT:    [[LP2:%.*]] = call i32 @llvm.callbr.landingpad.i32(i32 [[R]])
; CHECK-NEXT:    ret i32 [[LP2]]
entry:
  %r = callbr i32 asm "", "=r,!i"() to label %fallthrough [label %indirect]
fallthrough:
  %a = add i32 %r, 1
  ret i32 %a
indirect:
  ret i32 %r
}

; The default destination %join is also reached from %entry, so the edge is
; critical. It's split, and the PHI takes the landingpad's value from the new
; block. Without the split, ISel would have to copy the output into the PHI's
; register after the asm, where a terminator allows nothing.
define i32 @test_default_dest_shared(i1 %c) {
; CHECK-LABEL: define i32 @test_default_dest_shared(
; CHECK:       asm:
; CHECK-NEXT:    [[R:%.*]] = callbr i32 asm "", "=r,!i"()
; CHECK-NEXT:            to label %[[CRIT:asm.join_crit_edge]] [label %[[INDIRECT:.*]]]
; CHECK:       [[CRIT]]:
; CHECK-NEXT:    [[LP:%.*]] = call i32 @llvm.callbr.landingpad.i32(i32 [[R]])
; CHECK-NEXT:    br label %[[JOIN:.*]]
; CHECK:       [[JOIN]]:
; CHECK-NEXT:    [[P:%.*]] = phi i32 [ 0, %entry ], [ [[LP]], %[[CRIT]] ]
; CHECK-NEXT:    ret i32 [[P]]
; CHECK:       [[INDIRECT]]:
; CHECK-NEXT:    [[LP2:%.*]] = call i32 @llvm.callbr.landingpad.i32(i32 [[R]])
; CHECK-NEXT:    ret i32 [[LP2]]
entry:
  br i1 %c, label %asm, label %join
asm:
  %r = callbr i32 asm "", "=r,!i"() to label %join [label %indirect]
join:
  %p = phi i32 [ 0, %entry ], [ %r, %asm ]
  ret i32 %p
indirect:
  ret i32 %r
}

; The default destination is also the indirect one, so one block stands for
; two edges. Each edge gets its own block and landingpad, and %x merges them.
define i32 @test_default_is_indirect() {
; CHECK-LABEL: define i32 @test_default_is_indirect(
; CHECK:         [[R:%.*]] = callbr i32 asm "", "=r,!i"()
; CHECK-NEXT:            to label %[[DEF:.*]] [label %[[IND:.*]]]
; CHECK-DAG:   [[DEF]]:
; CHECK-DAG:     [[LP1:%.*]] = call i32 @llvm.callbr.landingpad.i32(i32 [[R]])
; CHECK-DAG:   [[IND]]:
; CHECK-DAG:     [[LP2:%.*]] = call i32 @llvm.callbr.landingpad.i32(i32 [[R]])
; CHECK:       x:
; CHECK-NEXT:    [[P:%.*]] = phi i32 [ {{.*}} ]
; CHECK-NEXT:    ret i32 [[P]]
entry:
  %r = callbr i32 asm "", "=r,!i"() to label %x [label %x]
x:
  ret i32 %r
}

; Debug records that describe the output follow the landingpad in each
; successor, rather than naming the callbr, whose value is gone there once the
; asm is a terminator.
define i32 @test_dbg_follows_landingpad() !dbg !5 {
; CHECK-LABEL: define i32 @test_dbg_follows_landingpad(
; CHECK:         [[R:%.*]] = callbr i32 asm "", "=r,!i"()
; CHECK:       fallthrough:
; CHECK-NEXT:    [[LP:%.*]] = call i32 @llvm.callbr.landingpad.i32(i32 [[R]])
; CHECK-NEXT:      #dbg_value(i32 [[LP]], [[VAR:![0-9]+]], !DIExpression(),
; CHECK-NEXT:    call void @use(i32 [[LP]])
; CHECK:       indirect:
; CHECK-NEXT:    [[LP2:%.*]] = call i32 @llvm.callbr.landingpad.i32(i32 [[R]])
; CHECK-NEXT:      #dbg_value(i32 [[LP2]], [[VAR]], !DIExpression(),
; CHECK-NEXT:    call void @use(i32 [[LP2]])
entry:
  %r = callbr i32 asm "", "=r,!i"() to label %fallthrough [label %indirect], !dbg !9
fallthrough:
    #dbg_value(i32 %r, !8, !DIExpression(), !9)
  call void @use(i32 %r), !dbg !9
  ret i32 0, !dbg !9
indirect:
    #dbg_value(i32 %r, !8, !DIExpression(), !9)
  call void @use(i32 %r), !dbg !9
  ret i32 1, !dbg !9
}

; A debug record in %join, which both successors reach, has no single
; landingpad that dominates it. Its value there would need a PHI, and making
; one only for debug info would let -g change codegen, so the location is
; killed instead. The uses in %a and %b are there so that the callbr's output
; is used and gets landingpads at all.
define i32 @test_dbg_at_join() !dbg !11 {
; CHECK-LABEL: define i32 @test_dbg_at_join(
; CHECK:         [[R:%.*]] = callbr i32 asm "", "=r,!i"()
; CHECK:       a:
; CHECK-NEXT:    [[LP:%.*]] = call i32 @llvm.callbr.landingpad.i32(i32 [[R]])
; CHECK-NEXT:    call void @use(i32 [[LP]])
; CHECK:       b:
; CHECK-NEXT:    [[LP2:%.*]] = call i32 @llvm.callbr.landingpad.i32(i32 [[R]])
; CHECK-NEXT:    call void @use(i32 [[LP2]])
; CHECK:       join:
; CHECK-NEXT:      #dbg_value(i32 poison, [[VAR:![0-9]+]], !DIExpression(),
; CHECK-NEXT:    ret i32 0
entry:
  %r = callbr i32 asm "", "=r,!i"() to label %a [label %b], !dbg !13
a:
  call void @use(i32 %r), !dbg !13
  br label %join, !dbg !13
b:
  call void @use(i32 %r), !dbg !13
  br label %join, !dbg !13
join:
    #dbg_value(i32 %r, !12, !DIExpression(), !13)
  ret i32 0, !dbg !13
}

; The output's only users are debug records, which aren't uses, so the callbr
; counts as unused and gets no landingpads or splits: adding them for debug
; info alone would let -g change codegen. Once the asm is a terminator, the
; callbr's value is gone in every successor, so the records' locations are
; killed in both.
define void @test_dbg_only_use() !dbg !14 {
; CHECK-LABEL: define void @test_dbg_only_use(
; CHECK-NOT:     landingpad
; CHECK-NOT:     crit_edge
; CHECK:       a:
; CHECK-NEXT:      #dbg_value(i32 poison, [[VAR:![0-9]+]], !DIExpression(),
; CHECK-NEXT:    ret void
; CHECK:       b:
; CHECK-NEXT:      #dbg_value(i32 poison, [[VAR]], !DIExpression(),
; CHECK-NEXT:    ret void
entry:
  %r = callbr i32 asm "", "=r,!i"() to label %a [label %b], !dbg !16
a:
    #dbg_value(i32 %r, !15, !DIExpression(), !16)
  ret void, !dbg !16
b:
    #dbg_value(i32 %r, !15, !DIExpression(), !16)
  ret void, !dbg !16
}

; These are unchanged: no landingpad and no split.

define void @test_void_callbr(i1 %c) {
; CHECK-LABEL: define void @test_void_callbr(
; CHECK-NOT:     landingpad
; CHECK-NOT:     crit_edge
; CHECK:         ret void
entry:
  br i1 %c, label %asm, label %join
asm:
  callbr void asm "", "!i"() to label %join [label %indirect]
join:
  ret void
indirect:
  ret void
}

define void @test_unused_output(i1 %c) {
; CHECK-LABEL: define void @test_unused_output(
; CHECK-NOT:     landingpad
; CHECK-NOT:     crit_edge
; CHECK:         ret void
entry:
  br i1 %c, label %asm, label %join
asm:
  %r = callbr i32 asm "", "=r,!i"() to label %join [label %indirect]
join:
  ret void
indirect:
  ret void
}

define i32 @test_no_indirect_dests(i1 %c) {
; CHECK-LABEL: define i32 @test_no_indirect_dests(
; CHECK-NOT:     landingpad
; CHECK-NOT:     crit_edge
; CHECK:         [[P:%.*]] = phi i32 [ 0, %entry ], [ [[R:%.*]], %asm ]
; CHECK-NEXT:    ret i32 [[P]]
entry:
  br i1 %c, label %asm, label %join
asm:
  %r = callbr i32 asm "", "=r"() to label %join []
join:
  %p = phi i32 [ 0, %entry ], [ %r, %asm ]
  ret i32 %p
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3, !4}

!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, producer: "clang", isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "t.c", directory: "/")
!3 = !{i32 2, !"Dwarf Version", i32 5}
!4 = !{i32 2, !"Debug Info Version", i32 3}
!5 = distinct !DISubprogram(name: "test_dbg_follows_landingpad", scope: !1, file: !1, line: 1, type: !6, scopeLine: 1, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!6 = !DISubroutineType(types: !7)
!7 = !{null}
!8 = !DILocalVariable(name: "r", scope: !5, file: !1, line: 1, type: !10)
!9 = !DILocation(line: 1, column: 1, scope: !5)
!10 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!11 = distinct !DISubprogram(name: "test_dbg_at_join", scope: !1, file: !1, line: 2, type: !6, scopeLine: 2, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!12 = !DILocalVariable(name: "r", scope: !11, file: !1, line: 2, type: !10)
!13 = !DILocation(line: 2, column: 1, scope: !11)
!14 = distinct !DISubprogram(name: "test_dbg_only_use", scope: !1, file: !1, line: 3, type: !6, scopeLine: 3, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!15 = !DILocalVariable(name: "r", scope: !14, file: !1, line: 3, type: !10)
!16 = !DILocation(line: 3, column: 1, scope: !14)
