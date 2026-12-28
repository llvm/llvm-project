; RUN: opt < %s -passes=sample-profile -sample-profile-file=%S/Inputs/coro-presplit-massage-VII.prof -sample-profile-coro-massage -S | FileCheck %s
; RUN: llvm-profdata merge --sample --extbinary %S/Inputs/coro-presplit-massage-VII.prof -o %t.extbinary.afdo
; RUN: opt < %s -passes=sample-profile -sample-profile-file=%t.extbinary.afdo -sample-profile-coro-massage -S | FileCheck %s
; RUN: llvm-profdata merge --sample --extbinary --use-md5 %S/Inputs/coro-presplit-massage-VII.prof -o %t.md5.afdo
; RUN: opt < %s -passes=sample-profile -sample-profile-file=%t.md5.afdo -sample-profile-coro-massage -S | FileCheck %s

; Test 7: The ramp is inlined into its caller in the profiled binary, so the
; ramp samples are under the caller, not at the top level. The loader cannot
; inline the pre-split coroutine into the caller, so it moves those samples to
; OutlineFunctionSamples. The coroutine takes its entry count from them (300 + 1)
; and still adds the .resume samples (work gets 300 from the ramp + 50 from
; .resume).

; CHECK-LABEL: define ptr @_Z7handlerv(i1 %go)
; CHECK-SAME: !prof ![[ENTRY_PROF:[0-9]+]]
; CHECK: br i1 %go, label %work, label %coro.ret, {{.*}}!prof ![[GO_BR:[0-9]+]]
; CHECK: call void @_Z4workv(), {{.*}}!prof ![[WORK:[0-9]+]]

; CHECK-DAG: ![[ENTRY_PROF]] = !{!"function_entry_count", i64 301}
; CHECK-DAG: ![[GO_BR]] = !{!"branch_weights", i32 351, i32 1}
; CHECK-DAG: ![[WORK]] = !{!"branch_weights", i32 350}

define void @_Z6callerv() #1 !dbg !10 {
entry:
  %h = call ptr @_Z7handlerv(i1 true), !dbg !11
  ret void, !dbg !11
}

define ptr @_Z7handlerv(i1 %go) #0 !dbg !6 {
entry:
  %id = call token @llvm.coro.id(i32 0, ptr null, ptr @_Z7handlerv, ptr null), !dbg !7
  %hdl = call ptr @llvm.coro.begin(token %id, ptr null), !dbg !7
  br i1 %go, label %work, label %coro.ret, !dbg !7

work:
  call void @_Z4workv(), !dbg !8
  br label %coro.ret, !dbg !8

coro.ret:
  call void @llvm.coro.end(ptr null, i1 false, token none), !dbg !7
  ret ptr %hdl, !dbg !7
}

declare void @_Z4workv()
declare token @llvm.coro.id(i32, ptr readnone, ptr readonly, ptr)
declare ptr @llvm.coro.begin(token, ptr writeonly)
declare void @llvm.coro.end(ptr, i1, token)

attributes #0 = { presplitcoroutine "use-sample-profile" }
attributes #1 = { "use-sample-profile" }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3, !4}

!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus_14, file: !1, isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, debugInfoForProfiling: true)
!1 = !DIFile(filename: "coro.cpp", directory: ".")
!2 = !{}
!3 = !{i32 7, !"Dwarf Version", i32 5}
!4 = !{i32 2, !"Debug Info Version", i32 3}
!5 = !DISubroutineType(types: !2)
!6 = distinct !DISubprogram(name: "handler", linkageName: "_Z7handlerv", scope: !1, file: !1, line: 40, type: !5, scopeLine: 40, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!7 = !DILocation(line: 40, column: 1, scope: !6)
!8 = !DILocation(line: 42, column: 3, scope: !6)
!10 = distinct !DISubprogram(name: "caller", linkageName: "_Z6callerv", scope: !1, file: !1, line: 50, type: !5, scopeLine: 50, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!11 = !DILocation(line: 51, column: 3, scope: !10)
