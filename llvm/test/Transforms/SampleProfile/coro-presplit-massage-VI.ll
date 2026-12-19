; RUN: opt < %s -passes=sample-profile -sample-profile-file=%S/Inputs/coro-presplit-massage-VI.prof -sample-profile-coro-massage -S | FileCheck %s
; RUN: llvm-profdata merge --sample --extbinary %S/Inputs/coro-presplit-massage-VI.prof -o %t.extbinary.afdo
; RUN: opt < %s -passes=sample-profile -sample-profile-file=%t.extbinary.afdo -sample-profile-coro-massage -S | FileCheck %s
; RUN: llvm-profdata merge --sample --extbinary --use-md5 %S/Inputs/coro-presplit-massage-VI.prof -o %t.md5.afdo
; RUN: opt < %s -passes=sample-profile -sample-profile-file=%t.md5.afdo -sample-profile-coro-massage -S | FileCheck %s

; Test 6: Merging .resume samples preserves:
; 1. Inlined callee profiles from .resume (getCallsiteSamples), including the
;    one at (0, 0). init_resume at (0, 0) stands for the await_resume of the
;    initial suspend, which runs in .resume after the first resume. Both
;    init_resume and hot_helper are inlined, and the branch in hot_helper gets
;    {1001, 1}.
; 2. Non-(0, 0) zero-count body records from .resume, so cold_after remains
;    Known-Zero and the branch to hot_after vs cold_after gets {501, 1}.
; 3. The total samples of the inlined callees from .resume. warm_helper has a
;    large total (5000) but a small line sample (10). It stays hot and gets
;    inlined, because its total samples are not recomputed from its lines.

; CHECK-LABEL: define ptr @_Z18coro_resume_inlinei(i32 %x)
; CHECK-SAME: !prof ![[ENTRY_PROF:[0-9]+]]
; CHECK-NOT: call i32 @_Z11init_resumei(
; CHECK-NOT: call i32 @_Z10hot_helperi(
; CHECK: br i1 %cmp.i{{[0-9]*}}, label %then.i, label %else.i, {{.*}}!prof ![[INLINE_BR:[0-9]+]]
; CHECK: {{^}}warm:
; CHECK-NOT: call i32 @_Z11warm_helperi(
; CHECK: br i1 %cond, label %hot_after, label %cold_after, {{.*}}!prof ![[ZERO_BR:[0-9]+]]

; CHECK-DAG: ![[ENTRY_PROF]] = !{!"function_entry_count", i64 1}
; CHECK-DAG: ![[INLINE_BR]] = !{!"branch_weights", i32 1001, i32 1}
; CHECK-DAG: ![[ZERO_BR]] = !{!"branch_weights", i32 501, i32 1}

declare void @_Z7consumei(i32)

define i32 @_Z11init_resumei(i32 %x) #1 !dbg !19 {
entry:
  %r = add i32 %x, 2, !dbg !20
  ret i32 %r, !dbg !20
}

define i32 @_Z11warm_helperi(i32 %x) #1 !dbg !21 {
entry:
  %r = mul i32 %x, 3, !dbg !22
  ret i32 %r, !dbg !22
}

define i32 @_Z10hot_helperi(i32 %x) #1 !dbg !15 {
entry:
  %cmp = icmp sgt i32 %x, 0, !dbg !16
  br i1 %cmp, label %then, label %else, !dbg !16

then:
  %a = add i32 %x, 1, !dbg !17
  ret i32 %a, !dbg !17

else:
  %b = sub i32 %x, 1, !dbg !18
  ret i32 %b, !dbg !18
}

define ptr @_Z18coro_resume_inlinei(i32 %x) #0 !dbg !6 {
entry:
  %id = call token @llvm.coro.id(i32 0, ptr null, ptr @_Z18coro_resume_inlinei, ptr null), !dbg !7
  %hdl = call ptr @llvm.coro.begin(token %id, ptr null), !dbg !7
  %go = icmp ne i32 %x, 0, !dbg !7
  br i1 %go, label %work, label %coro.ret, !dbg !7

work:
  %e = call i32 @_Z11init_resumei(i32 %x), !dbg !7
  %v = call i32 @_Z10hot_helperi(i32 %e), !dbg !8
  br label %warm, !dbg !8

warm:
  ; warm_helper has its own block. The sample loader inlines all calls in a
  ; block when one of them is hot, so this call must not share a block with
  ; init_resume or hot_helper.
  %w = call i32 @_Z11warm_helperi(i32 %v), !dbg !12
  call void @_Z7consumei(i32 %w), !dbg !9
  %cond = icmp sgt i32 %w, 10, !dbg !9
  br i1 %cond, label %hot_after, label %cold_after, !dbg !9

hot_after:
  call void @_Z7consumei(i32 1), !dbg !10
  br label %coro.ret, !dbg !10

cold_after:
  call void @_Z7consumei(i32 0), !dbg !11
  br label %coro.ret, !dbg !11

coro.ret:
  call void @llvm.coro.end(ptr null, i1 false, token none), !dbg !7
  ret ptr %hdl, !dbg !7
}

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
!6 = distinct !DISubprogram(name: "coro_resume_inline", linkageName: "_Z18coro_resume_inlinei", scope: !1, file: !1, line: 40, type: !5, scopeLine: 40, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!7 = !DILocation(line: 40, column: 1, scope: !6)
!8 = !DILocation(line: 42, column: 3, scope: !6)
!9 = !DILocation(line: 43, column: 3, scope: !6)
!10 = !DILocation(line: 44, column: 3, scope: !6)
!11 = !DILocation(line: 45, column: 3, scope: !6)
!12 = !DILocation(line: 41, column: 3, scope: !6)
!15 = distinct !DISubprogram(name: "hot_helper", linkageName: "_Z10hot_helperi", scope: !1, file: !1, line: 10, type: !5, scopeLine: 10, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!16 = !DILocation(line: 10, column: 3, scope: !15)
!17 = !DILocation(line: 11, column: 3, scope: !15)
!18 = !DILocation(line: 12, column: 3, scope: !15)
!19 = distinct !DISubprogram(name: "init_resume", linkageName: "_Z11init_resumei", scope: !1, file: !1, line: 1, type: !5, scopeLine: 1, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!20 = !DILocation(line: 2, column: 3, scope: !19)
!21 = distinct !DISubprogram(name: "warm_helper", linkageName: "_Z11warm_helperi", scope: !1, file: !1, line: 20, type: !5, scopeLine: 20, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!22 = !DILocation(line: 21, column: 3, scope: !21)
