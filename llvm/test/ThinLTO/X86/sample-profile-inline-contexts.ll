;; Check that ThinLTO pre-link records the sample profile contexts of the
;; functions, to find their profiles in the thin link: the GUID of the profile
;; name when it differs from the GUID of the function, and the top-level
;; functions (roots) whose profiles have the function inlined.
;;
;; caller (internal, in b) calls foo (in a), which calls bar and goo (in c).
;; goo calls helper (internal with a unique name, in c). In the profile, caller
;; inlines foo, which inlines goo but not bar there, and goo inlines helper.
;; foo's own top-level profile inlines bar. So pre-link marks foo -> bar
;; critical.

; RUN: rm -rf %t && split-file %s %t && cd %t
; RUN: llvm-profdata merge --sample --extbinary --gen-inline-context-roots prof.txt -o prof.afdo
; RUN: opt -passes='thinlto-pre-link<O2>' -pgo-kind=pgo-sample-use-pipeline -profile-file=prof.afdo -module-summary a.ll -o a.bc
; RUN: opt -passes='thinlto-pre-link<O2>' -pgo-kind=pgo-sample-use-pipeline -profile-file=prof.afdo -module-summary b.ll -o b.bc
; RUN: opt -passes='thinlto-pre-link<O2>' -pgo-kind=pgo-sample-use-pipeline -profile-file=prof.afdo -module-summary c.ll -o c.bc

;; Pre-link records the contexts in the entry counts and the summaries.
; RUN: llvm-dis a.bc -o - | FileCheck %s --check-prefix=PRE-A
; RUN: llvm-dis b.bc -o - | FileCheck %s --check-prefix=PRE-B
; RUN: llvm-dis c.bc -o - | FileCheck %s --check-prefix=PRE-C
; RUN: llvm-bcanalyzer -dump a.bc | FileCheck %s --check-prefix=SUMMARY-A
; RUN: llvm-bcanalyzer -dump b.bc | FileCheck %s --check-prefix=SUMMARY-B
; RUN: llvm-bcanalyzer -dump c.bc | FileCheck %s --check-prefix=SUMMARY-C

;; The GUIDs of the profile names of caller, foo, bar, goo and helper. caller
;; and helper are local, so their GUIDs differ from those of their profile
;; names, which pre-link records: caller has a top-level profile, while helper
;; is only inlined, so the inlinee GUID of its pairs is its profile name GUID.
; PRE-A: define {{.*}} @foo({{.*}} !prof ![[#FOO:]]
; PRE-A: ![[#FOO]] = !{!"function_entry_count", i64 {{[0-9]+}}, i64 -2012135647395072713, !"inline_context_roots", i64 6699318081062747564, i64 -1768971689307247648}
; PRE-B: define internal {{.*}} @caller({{.*}} !prof ![[#CALLER:]]
; PRE-B: ![[#CALLER]] = !{!"function_entry_count", i64 {{[0-9]+}}, i64 {{.*}}, !"sample_profile_guid", i64 -1768971689307247648}
; PRE-C: define internal {{.*}} @helper.__uniq.1234({{.*}} !prof ![[#HELPER:]] !guid ![[#HELPERGUID:]]
; PRE-C: ![[#HELPER]] = !{!"function_entry_count", i64 -1, !"inline_context_roots", i64 2346148624478191903, i64 -1768971689307247648}
; PRE-C: ![[#HELPERGUID]] = !{i64 -7810938592494641184}

;; The summaries record [profile name GUID, root GUIDs...].
; SUMMARY-A: <SAMPLE_PROFILE_CONTEXT op0=6699318081062747564 op1=-1768971689307247648/>
; SUMMARY-B: <SAMPLE_PROFILE_CONTEXT op0=-1768971689307247648/>
; SUMMARY-C: <SAMPLE_PROFILE_CONTEXT op0=-2012135647395072713 op1=6699318081062747564/>
; SUMMARY-C: <SAMPLE_PROFILE_CONTEXT op0=-8615427774636958612 op1=-1768971689307247648/>
; SUMMARY-C: <SAMPLE_PROFILE_CONTEXT op0=2346148624478191903 op1=-1768971689307247648/>

;--- prof.txt
caller:22200:100
 1: 100
 2: foo:22000
  1: 1000
  2: 10 bar:10
  3: goo:20000
   1: helper.__uniq.1234:20000
    1: 20000
  4: 1000
 3: 100
foo:42000:1000
 1: 1000
 2: bar:20000
  1: 20000
 3: 1000
 4: 1000

;--- a.ll
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define void @foo(i32 %x) #0 !dbg !5 {
entry:
  call void @bar(i32 %x), !dbg !7
  call void @goo(i32 %x), !dbg !8
  ret void, !dbg !9
}

declare void @bar(i32)
declare void @goo(i32)

attributes #0 = { nounwind uwtable "use-sample-profile" }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, emissionKind: LineTablesOnly, debugInfoForProfiling: true)
!1 = !DIFile(filename: "a.c", directory: "/")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i32 7, !"Dwarf Version", i32 5}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "foo", scope: !1, file: !1, line: 20, type: !4, scopeLine: 20, spFlags: DISPFlagDefinition, unit: !0)
!7 = !DILocation(line: 22, column: 3, scope: !5)
!8 = !DILocation(line: 23, column: 3, scope: !5)
!9 = !DILocation(line: 24, column: 1, scope: !5)

;--- b.ll
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define i32 @main(i32 %argc, ptr %argv) #0 !dbg !5 {
entry:
  call void @caller(i32 %argc), !dbg !7
  ret i32 0, !dbg !8
}

define internal void @caller(i32 %x) #1 !dbg !10 {
entry:
  call void @foo(i32 %x), !dbg !11
  ret void, !dbg !12
}

declare void @foo(i32)

attributes #0 = { nounwind uwtable "use-sample-profile" }
attributes #1 = { noinline nounwind uwtable "use-sample-profile" }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, emissionKind: LineTablesOnly, debugInfoForProfiling: true)
!1 = !DIFile(filename: "b.c", directory: "/")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i32 7, !"Dwarf Version", i32 5}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "main", scope: !1, file: !1, line: 1, type: !4, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
!7 = !DILocation(line: 2, column: 3, scope: !5)
!8 = !DILocation(line: 3, column: 3, scope: !5)
!10 = distinct !DISubprogram(name: "caller", scope: !1, file: !1, line: 10, type: !4, scopeLine: 10, spFlags: DISPFlagDefinition | DISPFlagLocalToUnit, unit: !0)
!11 = !DILocation(line: 12, column: 3, scope: !10)
!12 = !DILocation(line: 13, column: 1, scope: !10)

;--- c.ll
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

;; Keep helper alive after it is inlined into goo.
@helper_ptr = global ptr @helper.__uniq.1234

define void @bar(i32 %x) #0 !dbg !5 {
entry:
  call void @ext(i32 %x), !dbg !7
  ret void, !dbg !8
}

define void @goo(i32 %x) #0 !dbg !10 {
entry:
  call void @helper.__uniq.1234(i32 %x), !dbg !11
  ret void, !dbg !12
}

define internal void @helper.__uniq.1234(i32 %x) #1 !dbg !13 {
entry:
  call void @ext(i32 %x), !dbg !14
  ret void, !dbg !15
}

declare void @ext(i32)

attributes #0 = { nounwind uwtable "use-sample-profile" }
attributes #1 = { nounwind uwtable "use-sample-profile" "sample-profile-suffix-elision-policy"="selected" }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, emissionKind: LineTablesOnly, debugInfoForProfiling: true)
!1 = !DIFile(filename: "c.c", directory: "/")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i32 7, !"Dwarf Version", i32 5}
!4 = !DISubroutineType(types: !{})
!5 = distinct !DISubprogram(name: "bar", scope: !1, file: !1, line: 30, type: !4, scopeLine: 30, spFlags: DISPFlagDefinition, unit: !0)
!7 = !DILocation(line: 31, column: 3, scope: !5)
!8 = !DILocation(line: 32, column: 1, scope: !5)
!10 = distinct !DISubprogram(name: "goo", scope: !1, file: !1, line: 40, type: !4, scopeLine: 40, spFlags: DISPFlagDefinition, unit: !0)
!11 = !DILocation(line: 41, column: 3, scope: !10)
!12 = !DILocation(line: 42, column: 1, scope: !10)
!13 = distinct !DISubprogram(name: "helper", linkageName: "helper.__uniq.1234", scope: !1, file: !1, line: 50, type: !4, scopeLine: 50, spFlags: DISPFlagDefinition | DISPFlagLocalToUnit, unit: !0)
!14 = !DILocation(line: 51, column: 3, scope: !13)
!15 = !DILocation(line: 52, column: 1, scope: !13)
