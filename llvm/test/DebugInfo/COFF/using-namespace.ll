; RUN: llc < %s | FileCheck %s --check-prefix=ASM
; RUN: llc < %s -filetype=obj | llvm-readobj --codeview - | FileCheck %s

; File-scope imports of namespaces and modules are described by S_UNAMESPACE,
; as MSVC does for a file-scope `using namespace`. Imports in a namespace, using
; declarations and duplicates are not emitted. The include paths of imported
; modules are listed in an S_ENVBLOCK.
;
; C++ source, plus imports of a module `Top` and of its submodule `Top.Sub` as
; a Swift or Clang modules frontend would describe them:
;
; namespace NS { int f(); }
; namespace A { namespace B { int g(); } }
; using namespace NS;
; using namespace A::B;
; using namespace NS;
; using NS::f;
; namespace C { using namespace A; }
; int main() { return 0; }

; ASM:      .short  4388                    # Record kind: S_UNAMESPACE
; ASM-NEXT: .asciz  "NS"                    # Namespace
; ASM:      .short  4413                    # Record kind: S_ENVBLOCK
; ASM-NEXT: .byte   0                       # Reserved
; ASM-NEXT: .asciz  "include-path.Top"      # Key
; ASM-NEXT: .asciz  "C:\\modules\\Top"       # Value
; ASM-NEXT: .byte   0                       # End of fields

; CHECK:      UsingNamespaceSym {
; CHECK-NEXT:   Kind: S_UNAMESPACE (0x1124)
; CHECK-NEXT:   Namespace: NS
; CHECK-NEXT: }
; CHECK-NEXT: UsingNamespaceSym {
; CHECK-NEXT:   Kind: S_UNAMESPACE (0x1124)
; CHECK-NEXT:   Namespace: A::B
; CHECK-NEXT: }
; CHECK-NEXT: UsingNamespaceSym {
; CHECK-NEXT:   Kind: S_UNAMESPACE (0x1124)
; CHECK-NEXT:   Namespace: Top
; CHECK-NEXT: }
; CHECK-NEXT: UsingNamespaceSym {
; CHECK-NEXT:   Kind: S_UNAMESPACE (0x1124)
; CHECK-NEXT:   Namespace: Top::Sub
; CHECK-NEXT: }
; CHECK-NEXT: EnvBlockSym {
; CHECK-NEXT:   Kind: S_ENVBLOCK (0x113D)
; CHECK-NEXT:   Entries [
; CHECK-NEXT:     include-path.Top
; CHECK-NEXT:     C:\modules\Top
; CHECK-NEXT:   ]
; CHECK-NEXT: }
; CHECK-NOT:  S_UNAMESPACE
; CHECK-NOT:  S_ENVBLOCK

target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-windows-msvc"

define i32 @main() !dbg !20 {
  ret i32 0, !dbg !23
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!30, !31}

!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus_14, file: !1, producer: "clang", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug, imports: !2)
!1 = !DIFile(filename: "t.cpp", directory: "C:\\src")
!2 = !{!3, !4, !5, !6, !7, !8, !9}
!3 = !DIImportedEntity(tag: DW_TAG_imported_module, scope: !0, entity: !10, file: !1, line: 3)
!4 = !DIImportedEntity(tag: DW_TAG_imported_module, scope: !0, entity: !12, file: !1, line: 4)
!5 = !DIImportedEntity(tag: DW_TAG_imported_module, scope: !0, entity: !10, file: !1, line: 5)
!6 = !DIImportedEntity(tag: DW_TAG_imported_declaration, scope: !0, entity: !13, file: !1, line: 6)
!7 = !DIImportedEntity(tag: DW_TAG_imported_module, scope: !16, entity: !11, file: !1, line: 7)
!8 = !DIImportedEntity(tag: DW_TAG_imported_module, scope: !1, entity: !14, file: !1)
!9 = !DIImportedEntity(tag: DW_TAG_imported_module, scope: !1, entity: !15, file: !1)
!10 = !DINamespace(name: "NS", scope: null)
!11 = !DINamespace(name: "A", scope: null)
!12 = !DINamespace(name: "B", scope: !11)
!13 = !DISubprogram(name: "f", linkageName: "?f@NS@@YAHXZ", scope: !10, file: !1, line: 1, type: !21, flags: DIFlagPrototyped, spFlags: 0)
!14 = !DIModule(scope: null, name: "Top", includePath: "C:\\modules\\Top")
!15 = !DIModule(scope: !14, name: "Sub")
!16 = !DINamespace(name: "C", scope: null)
!20 = distinct !DISubprogram(name: "main", scope: !1, file: !1, line: 8, type: !21, scopeLine: 8, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition, unit: !0)
!21 = !DISubroutineType(types: !22)
!22 = !{!24}
!23 = !DILocation(line: 8, scope: !20)
!24 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!30 = !{i32 2, !"CodeView", i32 1}
!31 = !{i32 2, !"Debug Info Version", i32 3}
