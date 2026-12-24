; The runtime can be in the module of the code that is instrumented, with debug
; info, e.g. in an LTO build of a program that brings its own runtime. A call of
; such a function from a function with debug info is inlinable, so the verifier
; requires it to have a debug location. Check that the calls that the pass adds
; where there is no location to take, as in the prologue, get a line 0 location
; that is marked as implicit code, and that the other instructions of the
; prologue still have none.
;
; RUN: opt < %s -passes=asan -asan-use-after-scope -asan-use-after-return=never -S | FileCheck %s --check-prefixes=CHECK,NOUAR
; RUN: opt < %s -passes=asan -asan-use-after-scope -asan-use-after-return=runtime -S | FileCheck %s --check-prefixes=CHECK,UAR
; RUN: opt < %s -passes=asan -asan-use-after-scope -asan-use-after-return=always -S | FileCheck %s --check-prefix=ALWAYS

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

declare void @escape(ptr)
declare void @llvm.lifetime.start.p0(ptr)
declare void @llvm.lifetime.end.p0(ptr)

; A variable that is large enough to be poisoned with a call, at the entry and
; at the end of its lifetime.
define void @static_alloca() sanitize_address !dbg !6 {
; ALWAYS-LABEL: define void @static_alloca(
; ALWAYS:        call i64 @__asan_stack_malloc_always_5(i64 1184), !dbg [[ALOC:![0-9]+]]
; ALWAYS:        [[ALOC]] = !DILocation(line: 0, scope: !{{[0-9]+}}, isImplicitCode: true)
; CHECK-LABEL: define void @static_alloca(
; UAR:           call i64 @__asan_stack_malloc_5(i64 1184), !dbg [[SLOC:![0-9]+]]
; CHECK:         %MyAlloca = alloca i8, i64 1184, align 32{{$}}
; CHECK:         store i64 ptrtoint (ptr @static_alloca to i64), ptr %{{[0-9]+}}, align 8{{$}}
; NOUAR:         call void @__asan_set_shadow_f8(i64 %{{[0-9]+}}, i64 128), !dbg [[SLOC:![0-9]+]]
; UAR:           call void @__asan_set_shadow_f8(i64 %{{[0-9]+}}, i64 128), !dbg [[SLOC]]
; CHECK:         call void @__asan_set_shadow_00(i64 %{{[0-9]+}}, i64 128), !dbg [[LOC1:![0-9]+]]
; CHECK:         call void @__asan_set_shadow_f8(i64 %{{[0-9]+}}, i64 128), !dbg [[LOC1]]
; UAR:           call void @__asan_stack_free_5(i64 %{{[0-9]+}}, i64 1184), !dbg [[LOC2:![0-9]+]]
; NOUAR:         ret void, !dbg [[LOC2:![0-9]+]]
; UAR:           ret void, !dbg [[LOC2]]
entry:
  %buf = alloca [1024 x i8], align 1
  call void @llvm.lifetime.start.p0(ptr %buf), !dbg !7
  store i8 0, ptr %buf, align 1, !dbg !7
  call void @escape(ptr %buf), !dbg !7
  call void @llvm.lifetime.end.p0(ptr %buf), !dbg !7
  ret void, !dbg !8
}

; A dynamic alloca, which has no debug location itself.
define void @dynamic_alloca(i64 %n) sanitize_address !dbg !9 {
; CHECK-LABEL: define void @dynamic_alloca(
; CHECK:         call void @__asan_alloca_poison(i64 %{{[0-9]+}}, i64 %{{[0-9]+}}), !dbg [[DLOC:![0-9]+]]
; CHECK:         call void @__asan_allocas_unpoison(i64 %{{[0-9]+}}, i64 %{{[0-9]+}}), !dbg [[LOC3:![0-9]+]]
; CHECK:         ret void, !dbg [[LOC3]]
entry:
  %buf = alloca i8, i64 %n, align 1
  call void @escape(ptr %buf), !dbg !10
  ret void, !dbg !10
}

; The same without debug info: there is no location to give.
define void @no_subprogram() sanitize_address {
; CHECK-LABEL: define void @no_subprogram(
; UAR:           call i64 @__asan_stack_malloc_5(i64 1184){{$}}
; CHECK:         call void @__asan_set_shadow_f8(i64 %{{[0-9]+}}, i64 128){{$}}
; CHECK:         ret void{{$}}
entry:
  %buf = alloca [1024 x i8], align 1
  call void @llvm.lifetime.start.p0(ptr %buf)
  call void @escape(ptr %buf)
  call void @llvm.lifetime.end.p0(ptr %buf)
  ret void
}

; A function that is run when the module is loaded, which may be before the
; runtime is initialized.
define void @"\01+[Foo load]"() sanitize_address !dbg !23 {
; CHECK-LABEL: define void @"\01+[Foo load]"(
; CHECK-NEXT:    call void @__asan_init(), !dbg [[ILOC:![0-9]+]]
  ret void
}

; The runtime.
define void @__asan_init() !dbg !24 {
  ret void, !dbg !25
}
define i64 @__asan_stack_malloc_always_5(i64 %size) !dbg !26 {
  ret i64 0, !dbg !27
}
define void @__asan_set_shadow_00(i64 %addr, i64 %size) !dbg !11 {
  ret void, !dbg !12
}
define void @__asan_set_shadow_f8(i64 %addr, i64 %size) !dbg !13 {
  ret void, !dbg !14
}
define i64 @__asan_stack_malloc_5(i64 %size) !dbg !15 {
  ret i64 0, !dbg !16
}
define void @__asan_stack_free_5(i64 %addr, i64 %size) !dbg !17 {
  ret void, !dbg !18
}
define void @__asan_alloca_poison(i64 %addr, i64 %size) !dbg !19 {
  ret void, !dbg !20
}
define void @__asan_allocas_unpoison(i64 %top, i64 %bottom) !dbg !21 {
  ret void, !dbg !22
}

; CHECK-DAG: [[SSP:![0-9]+]] = distinct !DISubprogram(name: "static_alloca"
; CHECK-DAG: [[SLOC]] = !DILocation(line: 0, scope: [[SSP]], isImplicitCode: true)
; CHECK-DAG: [[LOC1]] = !DILocation(line: 12, column: 3, scope: [[SSP]])
; CHECK-DAG: [[LOC2]] = !DILocation(line: 13, column: 1, scope: [[SSP]])
; CHECK-DAG: [[DSP:![0-9]+]] = distinct !DISubprogram(name: "dynamic_alloca"
; CHECK-DAG: [[DLOC]] = !DILocation(line: 0, scope: [[DSP]], isImplicitCode: true)
; CHECK-DAG: [[LOC3]] = !DILocation(line: 22, column: 3, scope: [[DSP]])
; CHECK-DAG: [[ISP:![0-9]+]] = distinct !DISubprogram(name: "+[Foo load]"
; CHECK-DAG: [[ILOC]] = !DILocation(line: 0, scope: [[ISP]], isImplicitCode: true)

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3, !4}

!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus_14, file: !1, producer: "clang", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug, enums: !2, splitDebugInlining: false, nameTableKind: None)
!1 = !DIFile(filename: "test.cpp", directory: "/")
!2 = !{}
!3 = !{i32 7, !"Dwarf Version", i32 5}
!4 = !{i32 2, !"Debug Info Version", i32 3}
!5 = !DISubroutineType(types: !2)
!6 = distinct !DISubprogram(name: "static_alloca", scope: !1, file: !1, line: 10, type: !5, scopeLine: 10, spFlags: DISPFlagDefinition, unit: !0)
!7 = !DILocation(line: 12, column: 3, scope: !6)
!8 = !DILocation(line: 13, column: 1, scope: !6)
!9 = distinct !DISubprogram(name: "dynamic_alloca", scope: !1, file: !1, line: 20, type: !5, scopeLine: 20, spFlags: DISPFlagDefinition, unit: !0)
!10 = !DILocation(line: 22, column: 3, scope: !9)
!11 = distinct !DISubprogram(name: "__asan_set_shadow_00", scope: !1, file: !1, line: 30, type: !5, scopeLine: 30, spFlags: DISPFlagDefinition, unit: !0)
!12 = !DILocation(line: 30, column: 1, scope: !11)
!13 = distinct !DISubprogram(name: "__asan_set_shadow_f8", scope: !1, file: !1, line: 31, type: !5, scopeLine: 31, spFlags: DISPFlagDefinition, unit: !0)
!14 = !DILocation(line: 31, column: 1, scope: !13)
!15 = distinct !DISubprogram(name: "__asan_stack_malloc_5", scope: !1, file: !1, line: 32, type: !5, scopeLine: 32, spFlags: DISPFlagDefinition, unit: !0)
!16 = !DILocation(line: 32, column: 1, scope: !15)
!17 = distinct !DISubprogram(name: "__asan_stack_free_5", scope: !1, file: !1, line: 33, type: !5, scopeLine: 33, spFlags: DISPFlagDefinition, unit: !0)
!18 = !DILocation(line: 33, column: 1, scope: !17)
!19 = distinct !DISubprogram(name: "__asan_alloca_poison", scope: !1, file: !1, line: 34, type: !5, scopeLine: 34, spFlags: DISPFlagDefinition, unit: !0)
!20 = !DILocation(line: 34, column: 1, scope: !19)
!21 = distinct !DISubprogram(name: "__asan_allocas_unpoison", scope: !1, file: !1, line: 35, type: !5, scopeLine: 35, spFlags: DISPFlagDefinition, unit: !0)
!22 = !DILocation(line: 35, column: 1, scope: !21)
!23 = distinct !DISubprogram(name: "+[Foo load]", scope: !1, file: !1, line: 70, type: !5, scopeLine: 70, spFlags: DISPFlagDefinition, unit: !0)
!24 = distinct !DISubprogram(name: "__asan_init", scope: !1, file: !1, line: 80, type: !5, scopeLine: 80, spFlags: DISPFlagDefinition, unit: !0)
!25 = !DILocation(line: 80, column: 1, scope: !24)
!26 = distinct !DISubprogram(name: "__asan_stack_malloc_always_5", scope: !1, file: !1, line: 90, type: !5, scopeLine: 90, spFlags: DISPFlagDefinition, unit: !0)
!27 = !DILocation(line: 90, column: 1, scope: !26)
