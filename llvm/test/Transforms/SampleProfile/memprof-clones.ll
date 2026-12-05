; MemProfContextDisambiguation clones functions (F into F.memprof.N) at the
; start of the ThinLTO backend, before the sample profile loader runs. Check
; that a clone uses the profile of its original function without hiding the
; original from the loader:
; - @bar and its clone @bar.memprof.1 both get the profile of bar and promote
;   and inline their indirect call to @leaf, also when the profiled call graph
;   decides the processing order.
; - @caller promotes its indirect call to @bar, the original function.
; - @caller2 inlines its direct call to @bar.memprof.1 using the inline instance
;   of bar in its profile, then promotes the inlined indirect call to @leaf.
; - The internal clone @baz.__uniq.123.memprof.1 gets the profile of
;   baz.__uniq.123.
; - With CFI, @qux.cfi and its clone @qux.memprof.1.cfi both get the profile of
;   qux.
; - When the original @quux is only a declaration, its clone @quux.memprof.1
;   still gets the profile of quux.

; RUN: opt < %s -passes=sample-profile -sample-profile-file=%S/Inputs/memprof-clones.prof -S | FileCheck %s
; RUN: opt < %s -passes=sample-profile -sample-profile-file=%S/Inputs/memprof-clones.prof -use-profiled-call-graph=false -S | FileCheck %s

define i32 @leaf() #0 !dbg !4 {
  ret i32 42, !dbg !7
}

; CHECK-LABEL: define i32 @bar(
; CHECK-SAME: !prof [[ENTRY:![0-9]+]]
; CHECK: icmp eq ptr %fn, @leaf
define i32 @bar(ptr %fn) #0 !dbg !8 {
  %r = call i32 %fn(), !dbg !9
  ret i32 %r, !dbg !10
}

; CHECK-LABEL: define i32 @bar.memprof.1(
; CHECK-SAME: !prof [[ENTRY]]
; CHECK: icmp eq ptr %fn, @leaf
define i32 @bar.memprof.1(ptr %fn) #0 !dbg !11 {
  %r = call i32 %fn(), !dbg !12
  ret i32 %r, !dbg !13
}

; CHECK-LABEL: define i32 @caller(
; CHECK-SAME: !prof [[ENTRY]]
; CHECK: icmp eq ptr %fn, @bar{{$|,}}
define i32 @caller(ptr %fn, ptr %fn2) #0 !dbg !14 {
  %r = call i32 %fn(ptr %fn2), !dbg !15
  ret i32 %r, !dbg !16
}

; CHECK-LABEL: define i32 @caller2(
; CHECK-SAME: !prof [[ENTRY]]
; CHECK-NOT: call i32 @bar.memprof.1(
; CHECK: icmp eq ptr %fn, @leaf
; CHECK-NOT: call i32 @bar.memprof.1(
; CHECK: ret i32
define i32 @caller2(ptr %fn) #0 !dbg !21 {
  %r = call i32 @bar.memprof.1(ptr %fn), !dbg !22
  ret i32 %r, !dbg !23
}

; CHECK-LABEL: define internal i32 @baz.__uniq.123(
; CHECK-SAME: !prof [[ENTRY]]
define internal i32 @baz.__uniq.123() #1 !dbg !17 {
  ret i32 7, !dbg !18
}

; CHECK-LABEL: define internal i32 @baz.__uniq.123.memprof.1(
; CHECK-SAME: !prof [[ENTRY]]
define internal i32 @baz.__uniq.123.memprof.1() #1 !dbg !19 {
  ret i32 7, !dbg !20
}

define i32 @baz_user() #0 !dbg !24 {
  %a = call i32 @baz.__uniq.123(), !dbg !25
  %b = call i32 @baz.__uniq.123.memprof.1(), !dbg !26
  %r = add i32 %a, %b, !dbg !27
  ret i32 %r, !dbg !27
}

; CHECK-LABEL: define i32 @qux.cfi(
; CHECK-SAME: !prof [[ENTRY]]
define i32 @qux.cfi() #1 !dbg !28 {
  ret i32 9, !dbg !29
}

; CHECK-LABEL: define i32 @qux.memprof.1.cfi(
; CHECK-SAME: !prof [[ENTRY]]
define i32 @qux.memprof.1.cfi() #1 !dbg !30 {
  ret i32 9, !dbg !31
}

declare i32 @quux()

; CHECK-LABEL: define i32 @quux.memprof.1(
; CHECK-SAME: !prof [[ENTRY]]
define i32 @quux.memprof.1() #1 !dbg !32 {
  ret i32 11, !dbg !33
}

; CHECK: [[ENTRY]] = !{!"function_entry_count", i64 1001}

attributes #0 = { "use-sample-profile" }
attributes #1 = { "use-sample-profile" "sample-profile-suffix-elision-policy"="selected" }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !1, isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly)
!1 = !DIFile(filename: "memprof-clones.cc", directory: "/")
!2 = !{i32 2, !"Dwarf Version", i32 4}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = distinct !DISubprogram(name: "leaf", scope: !1, file: !1, line: 1, type: !5, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
!5 = !DISubroutineType(types: !6)
!6 = !{}
!7 = !DILocation(line: 2, column: 3, scope: !4)
!8 = distinct !DISubprogram(name: "bar", scope: !1, file: !1, line: 10, type: !5, scopeLine: 10, spFlags: DISPFlagDefinition, unit: !0)
!9 = !DILocation(line: 11, column: 3, scope: !8)
!10 = !DILocation(line: 12, column: 3, scope: !8)
!11 = distinct !DISubprogram(name: "bar", linkageName: "bar.memprof.1", scope: !1, file: !1, line: 10, type: !5, scopeLine: 10, spFlags: DISPFlagDefinition, unit: !0)
!12 = !DILocation(line: 11, column: 3, scope: !11)
!13 = !DILocation(line: 12, column: 3, scope: !11)
!14 = distinct !DISubprogram(name: "caller", scope: !1, file: !1, line: 20, type: !5, scopeLine: 20, spFlags: DISPFlagDefinition, unit: !0)
!15 = !DILocation(line: 21, column: 3, scope: !14)
!16 = !DILocation(line: 22, column: 3, scope: !14)
!17 = distinct !DISubprogram(name: "baz", linkageName: "baz.__uniq.123", scope: !1, file: !1, line: 30, type: !5, scopeLine: 30, spFlags: DISPFlagDefinition, unit: !0)
!18 = !DILocation(line: 31, column: 3, scope: !17)
!19 = distinct !DISubprogram(name: "baz", linkageName: "baz.__uniq.123.memprof.1", scope: !1, file: !1, line: 30, type: !5, scopeLine: 30, spFlags: DISPFlagDefinition, unit: !0)
!20 = !DILocation(line: 31, column: 3, scope: !19)
!21 = distinct !DISubprogram(name: "caller2", scope: !1, file: !1, line: 40, type: !5, scopeLine: 40, spFlags: DISPFlagDefinition, unit: !0)
!22 = !DILocation(line: 41, column: 3, scope: !21)
!23 = !DILocation(line: 42, column: 3, scope: !21)
!24 = distinct !DISubprogram(name: "baz_user", scope: !1, file: !1, line: 50, type: !5, scopeLine: 50, spFlags: DISPFlagDefinition, unit: !0)
!25 = !DILocation(line: 51, column: 3, scope: !24)
!26 = !DILocation(line: 52, column: 3, scope: !24)
!27 = !DILocation(line: 53, column: 3, scope: !24)
!28 = distinct !DISubprogram(name: "qux", linkageName: "qux.cfi", scope: !1, file: !1, line: 60, type: !5, scopeLine: 60, spFlags: DISPFlagDefinition, unit: !0)
!29 = !DILocation(line: 61, column: 3, scope: !28)
!30 = distinct !DISubprogram(name: "qux", linkageName: "qux.memprof.1.cfi", scope: !1, file: !1, line: 60, type: !5, scopeLine: 60, spFlags: DISPFlagDefinition, unit: !0)
!31 = !DILocation(line: 61, column: 3, scope: !30)
!32 = distinct !DISubprogram(name: "quux", linkageName: "quux.memprof.1", scope: !1, file: !1, line: 70, type: !5, scopeLine: 70, spFlags: DISPFlagDefinition, unit: !0)
!33 = !DILocation(line: 71, column: 3, scope: !32)
