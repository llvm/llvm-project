; RUN: opt -passes=mergefunc -S < %s | FileCheck %s --check-prefixes=CHECK,DEFAULT
; RUN: opt -passes=mergefunc -mergefunc-compare-nomerge-debug-locs -S < %s \
; RUN:   | FileCheck %s --check-prefixes=CHECK,COMPARE
; RUN: opt -passes='mergefunc<compare-nomerge-debug-locs>' -S < %s \
; RUN:   | FileCheck %s --check-prefixes=CHECK,COMPARE

; With -mergefunc-compare-nomerge-debug-locs, functions containing nomerge
; calls merge if the calls' debug locations match, apart from the functions'
; own subprograms and lexical blocks. The locations of other instructions don't
; matter.

; Same message, line, and column: merged.
; CHECK-LABEL: define i32 @same_a(
; CHECK:         call void @llvm.trap() #[[NOMERGE:[0-9]+]], !dbg ![[SAME_A_TRAP:[0-9]+]]
; DEFAULT-LABEL: define i32 @same_b(
; DEFAULT:         call void @llvm.trap() #[[NOMERGE]]
define i32 @same_a(i32 %v, i32 %n) !dbg !10 {
entry:
  %cmp = icmp uge i32 %v, %n, !dbg !11
  br i1 %cmp, label %fail, label %ok, !dbg !11

ok:
  %r = shl i32 %v, 1, !dbg !12
  ret i32 %r, !dbg !12

fail:
  call void @llvm.trap() #0, !dbg !13
  unreachable
}

define i32 @same_b(i32 %v, i32 %n) !dbg !20 {
entry:
  %cmp = icmp uge i32 %v, %n, !dbg !21
  br i1 %cmp, label %fail, label %ok, !dbg !21

ok:
  %r = shl i32 %v, 1, !dbg !22
  ret i32 %r, !dbg !22

fail:
  call void @llvm.trap() #0, !dbg !23
  unreachable
}

; Different messages: not merged.
; CHECK-LABEL: define i32 @msg_a(
; CHECK:         call void @llvm.trap() #[[NOMERGE]]
; CHECK-LABEL: define i32 @msg_b(
; CHECK:         call void @llvm.trap() #[[NOMERGE]]
define i32 @msg_a(i32 %v, i32 %n) !dbg !30 {
entry:
  %cmp = icmp uge i32 %v, %n, !dbg !31
  br i1 %cmp, label %fail, label %ok, !dbg !31

ok:
  %r = shl i32 %v, 2, !dbg !31
  ret i32 %r, !dbg !31

fail:
  call void @llvm.trap() #0, !dbg !32
  unreachable
}

define i32 @msg_b(i32 %v, i32 %n) !dbg !35 {
entry:
  %cmp = icmp uge i32 %v, %n, !dbg !36
  br i1 %cmp, label %fail, label %ok, !dbg !36

ok:
  %r = shl i32 %v, 2, !dbg !36
  ret i32 %r, !dbg !36

fail:
  call void @llvm.trap() #0, !dbg !37
  unreachable
}

; Same message on different lines: not merged.
; CHECK-LABEL: define i32 @line_a(
; CHECK:         call void @llvm.trap() #[[NOMERGE]]
; CHECK-LABEL: define i32 @line_b(
; CHECK:         call void @llvm.trap() #[[NOMERGE]]
define i32 @line_a(i32 %v, i32 %n) !dbg !40 {
entry:
  %cmp = icmp uge i32 %v, %n, !dbg !41
  br i1 %cmp, label %fail, label %ok, !dbg !41

ok:
  %r = shl i32 %v, 3, !dbg !41
  ret i32 %r, !dbg !41

fail:
  call void @llvm.trap() #0, !dbg !42
  unreachable
}

define i32 @line_b(i32 %v, i32 %n) !dbg !45 {
entry:
  %cmp = icmp uge i32 %v, %n, !dbg !46
  br i1 %cmp, label %fail, label %ok, !dbg !46

ok:
  %r = shl i32 %v, 3, !dbg !46
  ret i32 %r, !dbg !46

fail:
  call void @llvm.trap() #0, !dbg !47
  unreachable
}

; Distinct but equivalent message subprograms: merged.
; CHECK-LABEL: define i32 @dup_a(
; CHECK:         call void @llvm.trap() #[[NOMERGE]]
; DEFAULT-LABEL: define i32 @dup_b(
; DEFAULT:         call void @llvm.trap() #[[NOMERGE]]
define i32 @dup_a(i32 %v, i32 %n) !dbg !50 {
entry:
  %cmp = icmp uge i32 %v, %n, !dbg !51
  br i1 %cmp, label %fail, label %ok, !dbg !51

ok:
  %r = shl i32 %v, 4, !dbg !51
  ret i32 %r, !dbg !51

fail:
  call void @llvm.trap() #0, !dbg !52
  unreachable
}

define i32 @dup_b(i32 %v, i32 %n) !dbg !55 {
entry:
  %cmp = icmp uge i32 %v, %n, !dbg !56
  br i1 %cmp, label %fail, label %ok, !dbg !56

ok:
  %r = shl i32 %v, 4, !dbg !56
  ret i32 %r, !dbg !56

fail:
  call void @llvm.trap() #0, !dbg !58
  unreachable
}

; No debug info on either side: merged.
; CHECK-LABEL: define i32 @nodbg_a(
; CHECK:         call void @llvm.trap() #[[NOMERGE]]{{$}}
; DEFAULT-LABEL: define i32 @nodbg_b(
; DEFAULT:         call void @llvm.trap() #[[NOMERGE]]{{$}}
define i32 @nodbg_a(i32 %v, i32 %n) {
entry:
  %cmp = icmp uge i32 %v, %n
  br i1 %cmp, label %fail, label %ok

ok:
  %r = shl i32 %v, 5
  ret i32 %r

fail:
  call void @llvm.trap() #0
  unreachable
}

define i32 @nodbg_b(i32 %v, i32 %n) {
entry:
  %cmp = icmp uge i32 %v, %n
  br i1 %cmp, label %fail, label %ok

ok:
  %r = shl i32 %v, 5
  ret i32 %r

fail:
  call void @llvm.trap() #0
  unreachable
}

; nomerge on the callee's declaration: same rules.
; CHECK-LABEL: define i32 @callee_a(
; CHECK:         call void @nomerge_callee(), !dbg
; DEFAULT-LABEL: define i32 @callee_b(
; DEFAULT:         call void @nomerge_callee(), !dbg
; CHECK-LABEL: define i32 @callee_c(
; CHECK:         call void @nomerge_callee(), !dbg
define i32 @callee_a(i32 %v) !dbg !60 {
  call void @nomerge_callee(), !dbg !61
  %r = mul i32 %v, 7
  ret i32 %r
}

define i32 @callee_b(i32 %v) !dbg !62 {
  call void @nomerge_callee(), !dbg !63
  %r = mul i32 %v, 7
  ret i32 %r
}

define i32 @callee_c(i32 %v) !dbg !64 {
  call void @nomerge_callee(), !dbg !65
  %r = mul i32 %v, 7
  ret i32 %r
}

; Different columns: not merged.
; CHECK-LABEL: define i32 @col_a(
; CHECK:         call void @report() #[[NOMERGE]]
; CHECK-LABEL: define i32 @col_b(
; CHECK:         call void @report() #[[NOMERGE]]
define i32 @col_a(i32 %v) !dbg !100 {
  call void @report() #0, !dbg !101
  %r = mul i32 %v, 10
  ret i32 %r
}

define i32 @col_b(i32 %v) !dbg !102 {
  call void @report() #0, !dbg !103
  %r = mul i32 %v, 10
  ret i32 %r
}

; Different files through a lexical block file: not merged.
; CHECK-LABEL: define i32 @file_a(
; CHECK:         call void @report() #[[NOMERGE]]
; CHECK-LABEL: define i32 @file_b(
; CHECK:         call void @report() #[[NOMERGE]]
define i32 @file_a(i32 %v) !dbg !104 {
  call void @report() #0, !dbg !105
  %r = mul i32 %v, 11
  ret i32 %r
}

define i32 @file_b(i32 %v) !dbg !106 {
  call void @report() #0, !dbg !108
  %r = mul i32 %v, 11
  ret i32 %r
}

; Lexical blocks in the same file don't matter: merged.
; CHECK-LABEL: define i32 @block_a(
; CHECK:         call void @report() #[[NOMERGE]]
; DEFAULT-LABEL: define i32 @block_b(
; DEFAULT:         call void @report() #[[NOMERGE]]
define i32 @block_a(i32 %v) !dbg !110 {
  call void @report() #0, !dbg !111
  %r = mul i32 %v, 12
  ret i32 %r
}

define i32 @block_b(i32 %v) !dbg !112 {
  call void @report() #0, !dbg !114
  %r = mul i32 %v, 12
  ret i32 %r
}

; Inlined callees with different linkage names: not merged.
; CHECK-LABEL: define i32 @linkage_a(
; CHECK:         call void @report() #[[NOMERGE]]
; CHECK-LABEL: define i32 @linkage_b(
; CHECK:         call void @report() #[[NOMERGE]]
define i32 @linkage_a(i32 %v) !dbg !120 {
  call void @report() #0, !dbg !122
  %r = mul i32 %v, 13
  ret i32 %r
}

define i32 @linkage_b(i32 %v) !dbg !123 {
  call void @report() #0, !dbg !125
  %r = mul i32 %v, 13
  ret i32 %r
}

; Inlined callees declared on different lines: not merged.
; CHECK-LABEL: define i32 @decl_a(
; CHECK:         call void @report() #[[NOMERGE]]
; CHECK-LABEL: define i32 @decl_b(
; CHECK:         call void @report() #[[NOMERGE]]
define i32 @decl_a(i32 %v) !dbg !130 {
  call void @report() #0, !dbg !132
  %r = mul i32 %v, 14
  ret i32 %r
}

define i32 @decl_b(i32 %v) !dbg !133 {
  call void @report() #0, !dbg !135
  %r = mul i32 %v, 14
  ret i32 %r
}

; The function's own scope against an inlined callee's: not merged.
; CHECK-LABEL: define i32 @inlined_a(
; CHECK:         call void @report() #[[NOMERGE]]
; CHECK-LABEL: define i32 @inlined_b(
; CHECK:         call void @report() #[[NOMERGE]]
define i32 @inlined_a(i32 %v) !dbg !140 {
  call void @report() #0, !dbg !141
  %r = mul i32 %v, 15
  ret i32 %r
}

define i32 @inlined_b(i32 %v) !dbg !142 {
  call void @report() #0, !dbg !144
  %r = mul i32 %v, 15
  ret i32 %r
}

; Different inlining depths (recursive self-inlining): not merged.
; CHECK-LABEL: define i32 @depth_a(
; CHECK:         call void @report() #[[NOMERGE]]
; CHECK-LABEL: define i32 @depth_b(
; CHECK:         call void @report() #[[NOMERGE]]
define i32 @depth_a(i32 %v) !dbg !150 {
  call void @report() #0, !dbg !151
  %r = mul i32 %v, 16
  ret i32 %r
}

define i32 @depth_b(i32 %v) !dbg !152 {
  call void @report() #0, !dbg !154
  %r = mul i32 %v, 16
  ret i32 %r
}

; A location on one side only: not merged.
; CHECK-LABEL: define i32 @onedbg_a(
; CHECK:         call void @report() #[[NOMERGE]]
; CHECK-LABEL: define i32 @onedbg_b(
; CHECK:         call void @report() #[[NOMERGE]]
define i32 @onedbg_a(i32 %v) !dbg !160 {
  call void @report() #0, !dbg !161
  %r = mul i32 %v, 17, !dbg !161
  ret i32 %r, !dbg !161
}

define i32 @onedbg_b(i32 %v) !dbg !162 {
  call void @report() #0
  %r = mul i32 %v, 17, !dbg !163
  ret i32 %r, !dbg !163
}

; Unlocated calls in functions with debug info take the preceding line: not
; merged.
; CHECK-LABEL: define i32 @noloc_a(
; CHECK:         call void @report() #[[NOMERGE]]{{$}}
; CHECK-LABEL: define i32 @noloc_b(
; CHECK:         call void @report() #[[NOMERGE]]{{$}}
define i32 @noloc_a(i32 %v) !dbg !170 {
  %r = mul i32 %v, 18, !dbg !171
  call void @report() #0
  ret i32 %r, !dbg !171
}

define i32 @noloc_b(i32 %v) !dbg !172 {
  %r = mul i32 %v, 18, !dbg !173
  call void @report() #0
  ret i32 %r, !dbg !173
}

declare void @report()
declare void @llvm.trap()
declare void @nomerge_callee() #0

; COMPARE-LABEL: define i32 @same_b(
; COMPARE-NEXT:    [[RES:%.*]] = tail call i32 @same_a(
; COMPARE-NEXT:    ret i32 [[RES]]
; COMPARE-LABEL: define i32 @dup_b(
; COMPARE-NEXT:    [[RES:%.*]] = tail call i32 @dup_a(
; COMPARE-NEXT:    ret i32 [[RES]]
; COMPARE-LABEL: define i32 @nodbg_b(
; COMPARE-NEXT:    [[RES:%.*]] = tail call i32 @nodbg_a(
; COMPARE-NEXT:    ret i32 [[RES]]
; COMPARE-LABEL: define i32 @callee_b(
; COMPARE-NEXT:    [[RES:%.*]] = tail call i32 @callee_a(
; COMPARE-NEXT:    ret i32 [[RES]]
; COMPARE-LABEL: define i32 @block_b(
; COMPARE-NEXT:    [[RES:%.*]] = tail call i32 @block_a(
; COMPARE-NEXT:    ret i32 [[RES]]

; CHECK: attributes #[[NOMERGE]] = { nomerge }
attributes #0 = { nomerge }

; The surviving trap still names the shared message.
; CHECK-DAG: ![[SAME_A_TRAP]] = !DILocation(line: 0, scope: ![[MSG:[0-9]+]], inlinedAt:
; CHECK-DAG: ![[MSG]] = distinct !DISubprogram(name: "Swift runtime failure: message"

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3, !4}

!0 = distinct !DICompileUnit(language: DW_LANG_Swift, file: !1, producer: "swiftc", isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "t.swift", directory: "/")
!2 = !DIFile(filename: "<compiler-generated>", directory: "")
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !{i32 7, !"Dwarf Version", i32 5}
!5 = !DISubroutineType(types: !{})
!6 = distinct !DISubprogram(name: "Swift runtime failure: message", scope: !2, file: !2, type: !5, flags: DIFlagArtificial, spFlags: DISPFlagDefinition, unit: !0)
!7 = distinct !DISubprogram(name: "Swift runtime failure: other message", scope: !2, file: !2, type: !5, flags: DIFlagArtificial, spFlags: DISPFlagDefinition, unit: !0)
!8 = distinct !DISubprogram(name: "Swift runtime failure: message", scope: !2, file: !2, type: !5, flags: DIFlagArtificial, spFlags: DISPFlagDefinition, unit: !0)

; Two specializations of one generic function, so the traps share a source
; position. Only the other instructions' lines differ.
!10 = distinct !DISubprogram(name: "same_a", scope: !1, file: !1, line: 1, type: !5, scopeLine: 1, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!11 = !DILocation(line: 2, column: 3, scope: !10)
!12 = !DILocation(line: 3, column: 3, scope: !10)
!13 = !DILocation(line: 0, scope: !6, inlinedAt: !11)
!20 = distinct !DISubprogram(name: "same_b", scope: !1, file: !1, line: 1, type: !5, scopeLine: 1, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!21 = !DILocation(line: 2, column: 3, scope: !20)
!22 = !DILocation(line: 4, column: 3, scope: !20)
!23 = !DILocation(line: 0, scope: !6, inlinedAt: !21)

!30 = distinct !DISubprogram(name: "msg_a", scope: !1, file: !1, line: 10, type: !5, scopeLine: 10, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!31 = !DILocation(line: 11, column: 3, scope: !30)
!32 = !DILocation(line: 0, scope: !6, inlinedAt: !31)
!35 = distinct !DISubprogram(name: "msg_b", scope: !1, file: !1, line: 10, type: !5, scopeLine: 10, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!36 = !DILocation(line: 11, column: 3, scope: !35)
!37 = !DILocation(line: 0, scope: !7, inlinedAt: !36)

!40 = distinct !DISubprogram(name: "line_a", scope: !1, file: !1, line: 20, type: !5, scopeLine: 20, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!41 = !DILocation(line: 21, column: 3, scope: !40)
!42 = !DILocation(line: 0, scope: !6, inlinedAt: !41)
!45 = distinct !DISubprogram(name: "line_b", scope: !1, file: !1, line: 20, type: !5, scopeLine: 20, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!46 = !DILocation(line: 22, column: 3, scope: !45)
!47 = !DILocation(line: 0, scope: !6, inlinedAt: !46)

!50 = distinct !DISubprogram(name: "dup_a", scope: !1, file: !1, line: 30, type: !5, scopeLine: 30, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!51 = !DILocation(line: 31, column: 3, scope: !50)
!52 = !DILocation(line: 0, scope: !6, inlinedAt: !51)
!55 = distinct !DISubprogram(name: "dup_b", scope: !1, file: !1, line: 30, type: !5, scopeLine: 30, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!56 = !DILocation(line: 31, column: 3, scope: !55)
!58 = !DILocation(line: 0, scope: !8, inlinedAt: !56)

!60 = distinct !DISubprogram(name: "callee_a", scope: !1, file: !1, line: 40, type: !5, scopeLine: 40, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!61 = !DILocation(line: 41, column: 3, scope: !60)
!62 = distinct !DISubprogram(name: "callee_b", scope: !1, file: !1, line: 40, type: !5, scopeLine: 40, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!63 = !DILocation(line: 41, column: 3, scope: !62)
!64 = distinct !DISubprogram(name: "callee_c", scope: !1, file: !1, line: 40, type: !5, scopeLine: 40, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!65 = !DILocation(line: 42, column: 3, scope: !64)

!9 = !DIFile(filename: "u.swift", directory: "/")
!100 = distinct !DISubprogram(name: "col_a", scope: !1, file: !1, line: 50, type: !5, spFlags: DISPFlagDefinition, unit: !0)
!101 = !DILocation(line: 51, column: 3, scope: !100)
!102 = distinct !DISubprogram(name: "col_b", scope: !1, file: !1, line: 50, type: !5, spFlags: DISPFlagDefinition, unit: !0)
!103 = !DILocation(line: 51, column: 5, scope: !102)
!104 = distinct !DISubprogram(name: "file_a", scope: !1, file: !1, line: 52, type: !5, spFlags: DISPFlagDefinition, unit: !0)
!105 = !DILocation(line: 53, column: 3, scope: !104)
!106 = distinct !DISubprogram(name: "file_b", scope: !1, file: !1, line: 52, type: !5, spFlags: DISPFlagDefinition, unit: !0)
!107 = !DILexicalBlockFile(scope: !106, file: !9, discriminator: 0)
!108 = !DILocation(line: 53, column: 3, scope: !107)
!110 = distinct !DISubprogram(name: "block_a", scope: !1, file: !1, line: 54, type: !5, spFlags: DISPFlagDefinition, unit: !0)
!111 = !DILocation(line: 55, column: 3, scope: !110)
!112 = distinct !DISubprogram(name: "block_b", scope: !1, file: !1, line: 54, type: !5, spFlags: DISPFlagDefinition, unit: !0)
!113 = distinct !DILexicalBlock(scope: !112, file: !1, line: 54, column: 1)
!114 = !DILocation(line: 55, column: 3, scope: !113)

!120 = distinct !DISubprogram(name: "linkage_a", scope: !1, file: !1, line: 56, type: !5, spFlags: DISPFlagDefinition, unit: !0)
!121 = !DILocation(line: 57, column: 3, scope: !120)
!122 = !DILocation(line: 91, column: 3, scope: !126, inlinedAt: !121)
!123 = distinct !DISubprogram(name: "linkage_b", scope: !1, file: !1, line: 56, type: !5, spFlags: DISPFlagDefinition, unit: !0)
!124 = !DILocation(line: 57, column: 3, scope: !123)
!125 = !DILocation(line: 91, column: 3, scope: !127, inlinedAt: !124)
!126 = distinct !DISubprogram(name: "helper", linkageName: "$s1t6helperyyF", scope: !1, file: !1, line: 90, type: !5, spFlags: DISPFlagDefinition, unit: !0)
!127 = distinct !DISubprogram(name: "helper", linkageName: "$s1t6helperyySiF", scope: !1, file: !1, line: 90, type: !5, spFlags: DISPFlagDefinition, unit: !0)

!130 = distinct !DISubprogram(name: "decl_a", scope: !1, file: !1, line: 58, type: !5, spFlags: DISPFlagDefinition, unit: !0)
!131 = !DILocation(line: 59, column: 3, scope: !130)
!132 = !DILocation(line: 91, column: 3, scope: !136, inlinedAt: !131)
!133 = distinct !DISubprogram(name: "decl_b", scope: !1, file: !1, line: 58, type: !5, spFlags: DISPFlagDefinition, unit: !0)
!134 = !DILocation(line: 59, column: 3, scope: !133)
!135 = !DILocation(line: 91, column: 3, scope: !137, inlinedAt: !134)
!136 = distinct !DISubprogram(name: "helper", linkageName: "$s1t6helperyyF", scope: !1, file: !1, line: 90, type: !5, spFlags: DISPFlagDefinition, unit: !0)
!137 = distinct !DISubprogram(name: "helper", linkageName: "$s1t6helperyyF", scope: !1, file: !1, line: 80, type: !5, spFlags: DISPFlagDefinition, unit: !0)

!140 = distinct !DISubprogram(name: "inlined_a", scope: !1, file: !1, line: 60, type: !5, spFlags: DISPFlagDefinition, unit: !0)
!141 = !DILocation(line: 61, column: 3, scope: !140)
!142 = distinct !DISubprogram(name: "inlined_b", scope: !1, file: !1, line: 60, type: !5, spFlags: DISPFlagDefinition, unit: !0)
!143 = !DILocation(line: 61, column: 3, scope: !142)
!144 = !DILocation(line: 61, column: 3, scope: !126, inlinedAt: !143)

!150 = distinct !DISubprogram(name: "depth_a", scope: !1, file: !1, line: 62, type: !5, spFlags: DISPFlagDefinition, unit: !0)
!151 = !DILocation(line: 63, column: 3, scope: !150)
!152 = distinct !DISubprogram(name: "depth_b", scope: !1, file: !1, line: 62, type: !5, spFlags: DISPFlagDefinition, unit: !0)
!153 = !DILocation(line: 63, column: 3, scope: !152)
!154 = !DILocation(line: 63, column: 3, scope: !152, inlinedAt: !153)

!160 = distinct !DISubprogram(name: "onedbg_a", scope: !1, file: !1, line: 64, type: !5, spFlags: DISPFlagDefinition, unit: !0)
!161 = !DILocation(line: 65, column: 3, scope: !160)
!162 = distinct !DISubprogram(name: "onedbg_b", scope: !1, file: !1, line: 64, type: !5, spFlags: DISPFlagDefinition, unit: !0)
!163 = !DILocation(line: 65, column: 3, scope: !162)

!170 = distinct !DISubprogram(name: "noloc_a", scope: !1, file: !1, line: 66, type: !5, spFlags: DISPFlagDefinition, unit: !0)
!171 = !DILocation(line: 67, column: 3, scope: !170)
!172 = distinct !DISubprogram(name: "noloc_b", scope: !1, file: !1, line: 66, type: !5, spFlags: DISPFlagDefinition, unit: !0)
!173 = !DILocation(line: 68, column: 3, scope: !172)
