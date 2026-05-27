; RUN: llc < %s -filetype=obj | llvm-readobj - --codeview | FileCheck %s

; Clang's MS-ABI C++ dynamic-initializer (??__E*) and atexit-destructor
; (??__F*) stubs are compiler-generated and have no usable source line info
; (all instructions carry a DILocation with line 0). MSVC nonetheless emits
; an S_*PROC32_ID record for each stub in the per-module symbol stream,
; carrying the demangled `` `dynamic initializer for '<subject>'` `` /
; `` `dynamic atexit destructor for '<subject>'` `` name. Some tooling that
; consumes the .debug$S stream (e.g. Live++) looks these up. The CodeView
; backend used to drop the records because the function never produced a
; usable line entry; make sure the records survive.

; CHECK:        Kind: S_GPROC32_ID (0x1147)
; CHECK:        DisplayName: `dynamic initializer for 'foo'
; CHECK-NEXT:   LinkageName: ??__Efoo@@YAXXZ
; CHECK:        Kind: S_PROC_ID_END (0x114F)

; CHECK:        Kind: S_GPROC32_ID (0x1147)
; CHECK:        DisplayName: `dynamic atexit destructor for 'foo'
; CHECK-NEXT:   LinkageName: ??__Ffoo@@YAXXZ
; CHECK:        Kind: S_PROC_ID_END (0x114F)

; ModuleID = 'cxx-dynamic-init.cpp'
source_filename = "cxx-dynamic-init.cpp"
target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc19.44.35227"

%struct.S = type { i32 }

$"??__Efoo@@YAXXZ" = comdat any
$"??__Ffoo@@YAXXZ" = comdat any

@"?foo@@3US@@A" = dso_local global %struct.S zeroinitializer, align 4, !dbg !0
@llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 65535, ptr @"??__Efoo@@YAXXZ", ptr @"?foo@@3US@@A" }]

declare dso_local void @"??0S@@QEAA@XZ"(ptr) #0
declare dso_local void @"??1S@@QEAA@XZ"(ptr) #0
declare dso_local i32 @atexit(ptr) #0

; Function Attrs: noinline nounwind
define linkonce_odr dso_local void @"??__Efoo@@YAXXZ"() #0 comdat !dbg !11 {
  call void @"??0S@@QEAA@XZ"(ptr @"?foo@@3US@@A"), !dbg !14
  %1 = call i32 @atexit(ptr @"??__Ffoo@@YAXXZ"), !dbg !14
  ret void, !dbg !14
}

; Function Attrs: noinline nounwind
define linkonce_odr dso_local void @"??__Ffoo@@YAXXZ"() #0 comdat !dbg !15 {
  call void @"??1S@@QEAA@XZ"(ptr @"?foo@@3US@@A"), !dbg !16
  ret void, !dbg !16
}

attributes #0 = { noinline nounwind "target-cpu"="x86-64" }

!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!6, !7, !8}
!llvm.ident = !{!10}

!0 = !DIGlobalVariableExpression(var: !1, expr: !DIExpression())
!1 = distinct !DIGlobalVariable(name: "foo", linkageName: "?foo@@3US@@A", scope: !2, file: !3, line: 1, type: !4, isLocal: false, isDefinition: true)
!2 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus_14, file: !3, producer: "clang", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug, globals: !5, nameTableKind: None)
!3 = !DIFile(filename: "cxx-dynamic-init.cpp", directory: "/")
!4 = !DICompositeType(tag: DW_TAG_structure_type, name: "S", file: !3, line: 1, size: 32, flags: DIFlagTypePassByValue, identifier: ".?AUS@@")
!5 = !{!0}
!6 = !{i32 2, !"CodeView", i32 1}
!7 = !{i32 2, !"Debug Info Version", i32 3}
!8 = !{i32 1, !"wchar_size", i32 2}
!10 = !{!"clang"}
!11 = distinct !DISubprogram(name: "`dynamic initializer for 'foo'", linkageName: "??__Efoo@@YAXXZ", scope: !3, file: !3, type: !12, flags: DIFlagArtificial, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition, unit: !2)
!12 = !DISubroutineType(types: !13)
!13 = !{null}
!14 = !DILocation(line: 0, scope: !11)
!15 = distinct !DISubprogram(name: "`dynamic atexit destructor for 'foo'", linkageName: "??__Ffoo@@YAXXZ", scope: !3, file: !3, type: !12, flags: DIFlagArtificial, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition, unit: !2)
!16 = !DILocation(line: 0, scope: !15)
