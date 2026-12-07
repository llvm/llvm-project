; RUN: split-file %s %t
; RUN: opt -passes=sample-profile -sample-profile-prioritized-inline=false -sample-profile-merge-inlinee -sample-profile-file=%t/profile -S %t/input.ll | FileCheck %s
;
; A direct recursive call must not add its nested samples to its own profile.
; An alias has no direct Function and is not an indirect call. Do not guess its
; callee from the profile at the call site.
;
; CHECK-LABEL: define void @caller(
; CHECK-SAME: !prof ![[CALLER:[0-9]+]]
; CHECK-LABEL: define void @target(
; CHECK-SAME: !prof ![[TARGET:[0-9]+]]
; CHECK-DAG: ![[CALLER]] = !{!"function_entry_count", i64 101}
; CHECK-DAG: ![[TARGET]] = !{!"function_entry_count", i64 11}

;--- profile
caller:160:100
 1: caller:40
  1: 40
 2: target:20
  1: 20
target:10:10
 1: 10

;--- input.ll
@alias = alias void (), ptr @target

define void @caller() #0 !dbg !5 {
  call void @caller(), !dbg !7
  call void @alias(), !dbg !8
  ret void
}

define void @target() #0 !dbg !6 {
  ret void, !dbg !9
}

attributes #0 = { noinline "use-sample-profile" }
!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!4}
!0 = distinct !DICompileUnit(language: DW_LANG_C, file: !1, producer: "test", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly)
!1 = !DIFile(filename: "test.c", directory: "/")
!2 = !DISubroutineType(types: !3)
!3 = !{}
!4 = !{i32 2, !"Debug Info Version", i32 3}
!5 = distinct !DISubprogram(name: "caller", scope: !1, file: !1, line: 10, type: !2, scopeLine: 10, spFlags: DISPFlagDefinition, unit: !0)
!6 = distinct !DISubprogram(name: "target", scope: !1, file: !1, line: 20, type: !2, scopeLine: 20, spFlags: DISPFlagDefinition, unit: !0)
!7 = !DILocation(line: 11, column: 1, scope: !5)
!8 = !DILocation(line: 12, column: 1, scope: !5)
!9 = !DILocation(line: 21, column: 1, scope: !6)
