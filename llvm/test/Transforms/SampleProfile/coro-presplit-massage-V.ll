; RUN: opt < %s -passes=sample-profile -sample-profile-file=%S/Inputs/coro-presplit-massage-V.prof -sample-profile-coro-massage -S | FileCheck %s
; RUN: llvm-profdata merge --sample --extbinary %S/Inputs/coro-presplit-massage-V.prof -o %t.extbinary.afdo
; RUN: opt < %s -passes=sample-profile -sample-profile-file=%t.extbinary.afdo -sample-profile-coro-massage -S | FileCheck %s
; RUN: llvm-profdata merge --sample --extbinary %S/Inputs/coro-presplit-massage-V-nouniq.prof -o %t.nouniq.afdo
; RUN: opt < %s -passes=sample-profile -sample-profile-file=%t.nouniq.afdo -sample-profile-coro-massage -S | FileCheck %s
; RUN: llvm-profdata merge --sample --extbinary --use-md5 %S/Inputs/coro-presplit-massage-V-nouniq.prof -o %t.md5.afdo
; RUN: opt < %s -passes=sample-profile -sample-profile-file=%t.md5.afdo -sample-profile-coro-massage -S | FileCheck %s

; Test 5: names with ".__uniq.<hash>" (-funique-internal-linkage-names).
; The coroutine and its await_suspend wrapper have the hash in their IR names.
; For the wrapper, the hash is in the middle of the name.
; - coro-presplit-massage-V.prof keeps the hash in all names. The pass must
;   find the wrapper by its full name, so the await_ready branch goes to the
;   suspend path.
; - coro-presplit-massage-V-nouniq.prof drops the hash. The extbinary profile
;   records this, so the pass drops the hash from the IR names too and gets
;   the same result. An MD5 profile cannot record the hash, so the MD5 run
;   uses this profile.
; CHECK-LABEL: define ptr @_Z9uniq_corov.__uniq.12345()
; CHECK-SAME: !prof ![[ENTRY_PROF:[0-9]+]]
; CHECK: br i1 %r, label %await.ready, label %await.suspend, {{.*}}!prof ![[AWAIT_BR:[0-9]+]]

; CHECK-DAG: ![[ENTRY_PROF]] = !{!"function_entry_count", i64 101}
; CHECK-DAG: ![[AWAIT_BR]] = !{!"branch_weights", i32 2, i32 101}

declare i1 @_Z5readyv()
declare i32 @_Z6resumev()
declare void @_Z9uniq_corov.__uniq.12345.__await_suspend_wrapper__a(ptr, ptr) #1

define ptr @_Z9uniq_corov.__uniq.12345() #0 !dbg !6 {
entry:
  %id = call token @llvm.coro.id(i32 0, ptr null, ptr @_Z9uniq_corov.__uniq.12345, ptr null), !dbg !7
  %hdl = call ptr @llvm.coro.begin(token %id, ptr null), !dbg !7
  %r = call i1 @_Z5readyv(), !dbg !8
  br i1 %r, label %await.ready, label %await.suspend, !dbg !8

await.suspend:
  %s = call token @llvm.coro.save(ptr null), !dbg !8
  call void @llvm.coro.await.suspend.void(ptr null, ptr %hdl, ptr @_Z9uniq_corov.__uniq.12345.__await_suspend_wrapper__a), !dbg !8
  %sp = call i8 @llvm.coro.suspend(token %s, i1 false), !dbg !8
  switch i8 %sp, label %coro.ret [
    i8 0, label %await.ready
    i8 1, label %coro.ret
  ], !dbg !9

await.ready:
  %v = call i32 @_Z6resumev(), !dbg !10
  br label %coro.ret, !dbg !10

coro.ret:
  call void @llvm.coro.end(ptr null, i1 false, token none), !dbg !7
  ret ptr %hdl, !dbg !7
}

declare token @llvm.coro.id(i32, ptr readnone, ptr readonly, ptr)
declare ptr @llvm.coro.begin(token, ptr writeonly)
declare token @llvm.coro.save(ptr)
declare void @llvm.coro.await.suspend.void(ptr, ptr, ptr)
declare i8 @llvm.coro.suspend(token, i1)
declare void @llvm.coro.end(ptr, i1, token)

attributes #0 = { presplitcoroutine "use-sample-profile" "sample-profile-suffix-elision-policy"="selected" }
attributes #1 = { "sample-profile-suffix-elision-policy"="selected" }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3, !4}

!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus_14, file: !1, isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, debugInfoForProfiling: true)
!1 = !DIFile(filename: "coro.cpp", directory: ".")
!2 = !{}
!3 = !{i32 7, !"Dwarf Version", i32 5}
!4 = !{i32 2, !"Debug Info Version", i32 3}
!5 = !DISubroutineType(types: !2)
!6 = distinct !DISubprogram(name: "uniq_coro", linkageName: "_Z9uniq_corov.__uniq.12345", scope: !1, file: !1, line: 40, type: !5, scopeLine: 40, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!7 = !DILocation(line: 40, column: 1, scope: !6)
!8 = !DILocation(line: 41, column: 3, scope: !6)
!9 = !DILocation(line: 41, column: 3, scope: !11)
!10 = !DILocation(line: 41, column: 3, scope: !12)
!11 = !DILexicalBlockFile(scope: !6, file: !1, discriminator: 2)
!12 = !DILexicalBlockFile(scope: !6, file: !1, discriminator: 6)
