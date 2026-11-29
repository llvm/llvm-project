; RUN: opt < %s -passes=sample-profile -sample-profile-file=%S/Inputs/coro-presplit-massage-IV.prof -sample-profile-coro-massage -S | FileCheck %s
; RUN: llvm-profdata merge --sample --extbinary %S/Inputs/coro-presplit-massage-IV.prof -o %t.extbinary.afdo
; RUN: opt < %s -passes=sample-profile -sample-profile-file=%t.extbinary.afdo -sample-profile-coro-massage -S | FileCheck %s
; RUN: llvm-profdata merge --sample --extbinary --use-md5 %S/Inputs/coro-presplit-massage-IV.prof -o %t.md5.afdo
; RUN: opt < %s -passes=sample-profile -sample-profile-file=%t.md5.afdo -sample-profile-coro-massage -S | FileCheck %s

; Test 4: await_suspend that returns bool or a coroutine handle.
; - bool1: await_suspend returns bool and its wrapper has samples. Clang puts
;   llvm.coro.suspend in a successor of the block that calls await_suspend.
;   The wrapper samples weight the block that calls await_suspend, so the
;   await_ready branch goes to the suspend path. The wrapper samples are only
;   an upper bound of the suspend count, but they also weight llvm.coro.suspend,
;   so the branch on the await_suspend result goes to the suspend path.
; - bool0: await_suspend returns bool and its wrapper has no samples. The
;   co_await never suspends, so all flow at the await_ready branch goes to the
;   ready path.
; - handle: await_suspend returns a coroutine handle (symmetric transfer) and
;   its wrapper has samples. The wrapper samples weight llvm.coro.suspend, so
;   the await_ready branch goes to the suspend path.
; CHECK-LABEL: define ptr @_Z15coro_bool_handlev()
; CHECK-SAME: !prof ![[ENTRY_PROF:[0-9]+]]
; CHECK: br i1 %r1, label %bool1.ready, label %bool1.suspend, {{.*}}!prof ![[BOOL1_BR:[0-9]+]]
; CHECK: br i1 %c1, label %bool1.suspend.bool, label %bool1.ready, {{.*}}!prof ![[BOOL1_SUSPEND_BR:[0-9]+]]
; CHECK: br i1 %r2, label %bool0.ready, label %bool0.suspend, {{.*}}!prof ![[BOOL0_BR:[0-9]+]]
; CHECK: br i1 %r3, label %handle.ready, label %handle.suspend, {{.*}}!prof ![[HANDLE_BR:[0-9]+]]

; CHECK-DAG: ![[ENTRY_PROF]] = !{!"function_entry_count", i64 101}
; CHECK-DAG: ![[BOOL1_BR]] = !{!"branch_weights", i32 2, i32 101}
; CHECK-DAG: ![[BOOL1_SUSPEND_BR]] = !{!"branch_weights", i32 101, i32 1}
; CHECK-DAG: ![[BOOL0_BR]] = !{!"branch_weights", i32 101, i32 0}
; CHECK-DAG: ![[HANDLE_BR]] = !{!"branch_weights", i32 1, i32 101}

declare i1 @_Z11bool1_readyv()
declare i32 @_Z12bool1_resumev()
declare i1 @_Z11bool0_readyv()
declare i32 @_Z12bool0_resumev()
declare i1 @_Z12handle_readyv()
declare i32 @_Z13handle_resumev()
declare i1 @_Z15coro_bool_handlev.__await_suspend_wrapper__bool1(ptr, ptr) #1
declare i1 @_Z15coro_bool_handlev.__await_suspend_wrapper__bool0(ptr, ptr) #1
declare ptr @_Z15coro_bool_handlev.__await_suspend_wrapper__handle(ptr, ptr) #1

define ptr @_Z15coro_bool_handlev() #0 !dbg !6 {
entry:
  %id = call token @llvm.coro.id(i32 0, ptr null, ptr @_Z15coro_bool_handlev, ptr null), !dbg !7
  %hdl = call ptr @llvm.coro.begin(token %id, ptr null), !dbg !7
  %r1 = call i1 @_Z11bool1_readyv(), !dbg !8
  br i1 %r1, label %bool1.ready, label %bool1.suspend, !dbg !8

bool1.suspend:
  %s1 = call token @llvm.coro.save(ptr null), !dbg !8
  %c1 = call i1 @llvm.coro.await.suspend.bool(ptr null, ptr %hdl, ptr @_Z15coro_bool_handlev.__await_suspend_wrapper__bool1), !dbg !8
  br i1 %c1, label %bool1.suspend.bool, label %bool1.ready, !dbg !8

bool1.suspend.bool:
  %sp1 = call i8 @llvm.coro.suspend(token %s1, i1 false), !dbg !8
  switch i8 %sp1, label %coro.ret [
    i8 0, label %bool1.ready
    i8 1, label %coro.ret
  ], !dbg !9

bool1.ready:
  %v1 = call i32 @_Z12bool1_resumev(), !dbg !10
  br label %bool0.check, !dbg !10

bool0.check:
  %r2 = call i1 @_Z11bool0_readyv(), !dbg !11
  br i1 %r2, label %bool0.ready, label %bool0.suspend, !dbg !11

bool0.suspend:
  %s2 = call token @llvm.coro.save(ptr null), !dbg !11
  %c2 = call i1 @llvm.coro.await.suspend.bool(ptr null, ptr %hdl, ptr @_Z15coro_bool_handlev.__await_suspend_wrapper__bool0), !dbg !11
  br i1 %c2, label %bool0.suspend.bool, label %bool0.ready, !dbg !11

bool0.suspend.bool:
  %sp2 = call i8 @llvm.coro.suspend(token %s2, i1 false), !dbg !11
  switch i8 %sp2, label %coro.ret [
    i8 0, label %bool0.ready
    i8 1, label %coro.ret
  ], !dbg !12

bool0.ready:
  %v2 = call i32 @_Z12bool0_resumev(), !dbg !13
  br label %handle.check, !dbg !13

handle.check:
  %r3 = call i1 @_Z12handle_readyv(), !dbg !16
  br i1 %r3, label %handle.ready, label %handle.suspend, !dbg !16

handle.suspend:
  %s3 = call token @llvm.coro.save(ptr null), !dbg !16
  call void @llvm.coro.await.suspend.handle(ptr null, ptr %hdl, ptr @_Z15coro_bool_handlev.__await_suspend_wrapper__handle), !dbg !16
  %sp3 = call i8 @llvm.coro.suspend(token %s3, i1 false), !dbg !16
  switch i8 %sp3, label %coro.ret [
    i8 0, label %handle.ready
    i8 1, label %coro.ret
  ], !dbg !17

handle.ready:
  %v3 = call i32 @_Z13handle_resumev(), !dbg !18
  br label %coro.ret, !dbg !18

coro.ret:
  call void @llvm.coro.end(ptr null, i1 false, token none), !dbg !7
  ret ptr %hdl, !dbg !7
}

declare token @llvm.coro.id(i32, ptr readnone, ptr readonly, ptr)
declare ptr @llvm.coro.begin(token, ptr writeonly)
declare token @llvm.coro.save(ptr)
declare i1 @llvm.coro.await.suspend.bool(ptr, ptr, ptr)
declare void @llvm.coro.await.suspend.handle(ptr, ptr, ptr)
declare i8 @llvm.coro.suspend(token, i1)
declare void @llvm.coro.end(ptr, i1, token)

attributes #0 = { presplitcoroutine "use-sample-profile" }
attributes #1 = { "sample-profile-suffix-elision-policy"="selected" }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3, !4}

!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus_14, file: !1, isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, debugInfoForProfiling: true)
!1 = !DIFile(filename: "coro.cpp", directory: ".")
!2 = !{}
!3 = !{i32 7, !"Dwarf Version", i32 5}
!4 = !{i32 2, !"Debug Info Version", i32 3}
!5 = !DISubroutineType(types: !2)
!6 = distinct !DISubprogram(name: "coro_bool_handle", linkageName: "_Z15coro_bool_handlev", scope: !1, file: !1, line: 30, type: !5, scopeLine: 30, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!7 = !DILocation(line: 30, column: 1, scope: !6)
!8 = !DILocation(line: 31, column: 3, scope: !6)
!9 = !DILocation(line: 31, column: 3, scope: !14)
!10 = !DILocation(line: 31, column: 3, scope: !15)
!11 = !DILocation(line: 33, column: 3, scope: !6)
!12 = !DILocation(line: 33, column: 3, scope: !14)
!13 = !DILocation(line: 33, column: 3, scope: !15)
!14 = !DILexicalBlockFile(scope: !6, file: !1, discriminator: 2)
!15 = !DILexicalBlockFile(scope: !6, file: !1, discriminator: 6)
!16 = !DILocation(line: 35, column: 3, scope: !6)
!17 = !DILocation(line: 35, column: 3, scope: !14)
!18 = !DILocation(line: 35, column: 3, scope: !15)
