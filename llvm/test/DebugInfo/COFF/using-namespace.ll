; RUN: llc < %s | FileCheck %s --check-prefix=ASM
; RUN: llc < %s -filetype=obj | llvm-readobj --codeview - | FileCheck %s

; Like MSVC, every named namespace is described by an S_UNAMESPACE holding its
; unqualified name. Imported modules are described by their qualified name.
; The include paths of imported modules are listed in an S_ENVBLOCK.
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
; namespace P { namespace X { int v; } }
; namespace Q { namespace X { struct S { int i; } s; } }
; namespace { int w; }
; namespace I { __forceinline void h() { P::X::v = 0; } }
; int main() { I::h(); return Q::X::s.i + w; }

; ASM:      .short  4388                    # Record kind: S_UNAMESPACE
; ASM-NEXT: .asciz  "I"                     # Namespace
; ASM:      .short  4413                    # Record kind: S_ENVBLOCK
; ASM-NEXT: .byte   0                       # Reserved
; ASM-NEXT: .asciz  "include-path.Top"      # Key
; ASM-NEXT: .asciz  "C:\\modules\\Top"       # Value
; ASM-NEXT: .byte   0                       # End of fields

; CHECK:      UsingNamespaceSym {
; CHECK-NEXT:   Kind: S_UNAMESPACE (0x1124)
; CHECK-NEXT:   Namespace: I
; CHECK-NEXT: }
; CHECK-NEXT: UsingNamespaceSym {
; CHECK-NEXT:   Kind: S_UNAMESPACE (0x1124)
; CHECK-NEXT:   Namespace: X
; CHECK-NEXT: }
; CHECK-NEXT: UsingNamespaceSym {
; CHECK-NEXT:   Kind: S_UNAMESPACE (0x1124)
; CHECK-NEXT:   Namespace: P
; CHECK-NEXT: }
; CHECK-NEXT: UsingNamespaceSym {
; CHECK-NEXT:   Kind: S_UNAMESPACE (0x1124)
; CHECK-NEXT:   Namespace: X
; CHECK-NEXT: }
; CHECK-NEXT: UsingNamespaceSym {
; CHECK-NEXT:   Kind: S_UNAMESPACE (0x1124)
; CHECK-NEXT:   Namespace: Q
; CHECK-NEXT: }
; CHECK-NEXT: UsingNamespaceSym {
; CHECK-NEXT:   Kind: S_UNAMESPACE (0x1124)
; CHECK-NEXT:   Namespace: NS
; CHECK-NEXT: }
; CHECK-NEXT: UsingNamespaceSym {
; CHECK-NEXT:   Kind: S_UNAMESPACE (0x1124)
; CHECK-NEXT:   Namespace: B
; CHECK-NEXT: }
; CHECK-NEXT: UsingNamespaceSym {
; CHECK-NEXT:   Kind: S_UNAMESPACE (0x1124)
; CHECK-NEXT:   Namespace: A
; CHECK-NEXT: }
; CHECK-NEXT: UsingNamespaceSym {
; CHECK-NEXT:   Kind: S_UNAMESPACE (0x1124)
; CHECK-NEXT:   Namespace: C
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

%"struct.Q::X::S" = type { i32 }

@"?v@X@P@@3HA" = dso_local global i32 0, align 4, !dbg !30
@"?s@X@Q@@3US@12@A" = dso_local global %"struct.Q::X::S" zeroinitializer, align 4, !dbg !34
@"?w@?A0x2b6a8d17@@3HA" = internal global i32 0, align 4, !dbg !41

define dso_local i32 @main() !dbg !20 {
  store i32 0, ptr @"?v@X@P@@3HA", align 4, !dbg !46
  %1 = load i32, ptr @"?s@X@Q@@3US@12@A", align 4, !dbg !23
  %2 = load i32, ptr @"?w@?A0x2b6a8d17@@3HA", align 4, !dbg !23
  %3 = add nsw i32 %1, %2, !dbg !23
  ret i32 %3, !dbg !23
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!50, !51}

!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus_14, file: !1, producer: "clang", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug, globals: !2, imports: !3)
!1 = !DIFile(filename: "t.cpp", directory: "C:\\src")
!2 = !{!30, !34, !41}
!3 = !{!4, !5, !6, !7, !8, !9, !17}
!4 = !DIImportedEntity(tag: DW_TAG_imported_module, scope: !0, entity: !10, file: !1, line: 3)
!5 = !DIImportedEntity(tag: DW_TAG_imported_module, scope: !0, entity: !12, file: !1, line: 4)
!6 = !DIImportedEntity(tag: DW_TAG_imported_module, scope: !0, entity: !10, file: !1, line: 5)
!7 = !DIImportedEntity(tag: DW_TAG_imported_declaration, scope: !0, entity: !13, file: !1, line: 6)
!8 = !DIImportedEntity(tag: DW_TAG_imported_module, scope: !16, entity: !11, file: !1, line: 7)
!9 = !DIImportedEntity(tag: DW_TAG_imported_module, scope: !1, entity: !14, file: !1)
!10 = !DINamespace(name: "NS", scope: null)
!11 = !DINamespace(name: "A", scope: null)
!12 = !DINamespace(name: "B", scope: !11)
!13 = !DISubprogram(name: "f", linkageName: "?f@NS@@YAHXZ", scope: !10, file: !1, line: 1, type: !21, flags: DIFlagPrototyped, spFlags: 0)
!14 = !DIModule(scope: null, name: "Top", includePath: "C:\\modules\\Top")
!15 = !DIModule(scope: !14, name: "Sub")
!16 = !DINamespace(name: "C", scope: null)
!17 = !DIImportedEntity(tag: DW_TAG_imported_module, scope: !1, entity: !15, file: !1)
!20 = distinct !DISubprogram(name: "main", scope: !1, file: !1, line: 12, type: !21, scopeLine: 12, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition, unit: !0)
!21 = !DISubroutineType(types: !22)
!22 = !{!24}
!23 = !DILocation(line: 12, scope: !20)
!24 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!30 = !DIGlobalVariableExpression(var: !31, expr: !DIExpression())
!31 = distinct !DIGlobalVariable(name: "v", linkageName: "?v@X@P@@3HA", scope: !32, file: !1, line: 8, type: !24, isLocal: false, isDefinition: true)
!32 = !DINamespace(name: "X", scope: !33)
!33 = !DINamespace(name: "P", scope: null)
!34 = !DIGlobalVariableExpression(var: !35, expr: !DIExpression())
!35 = distinct !DIGlobalVariable(name: "s", linkageName: "?s@X@Q@@3US@12@A", scope: !36, file: !1, line: 9, type: !38, isLocal: false, isDefinition: true)
!36 = !DINamespace(name: "X", scope: !37)
!37 = !DINamespace(name: "Q", scope: null)
!38 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "S", scope: !36, file: !1, line: 9, size: 32, flags: DIFlagTypePassByValue, elements: !39, identifier: ".?AUS@X@Q@@")
!39 = !{!40}
!40 = !DIDerivedType(tag: DW_TAG_member, name: "i", scope: !38, file: !1, line: 9, baseType: !24, size: 32)
!41 = !DIGlobalVariableExpression(var: !42, expr: !DIExpression())
!42 = distinct !DIGlobalVariable(name: "w", linkageName: "?w@?A0x2b6a8d17@@3HA", scope: !43, file: !1, line: 10, type: !24, isLocal: true, isDefinition: true)
!43 = !DINamespace(scope: null)
!44 = distinct !DISubprogram(name: "h", linkageName: "?h@I@@YAXXZ", scope: !45, file: !1, line: 11, type: !47, scopeLine: 11, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition, unit: !0)
!45 = !DINamespace(name: "I", scope: null)
!46 = !DILocation(line: 11, scope: !44, inlinedAt: !23)
!47 = !DISubroutineType(types: !48)
!48 = !{null}
!50 = !{i32 2, !"CodeView", i32 1}
!51 = !{i32 2, !"Debug Info Version", i32 3}
