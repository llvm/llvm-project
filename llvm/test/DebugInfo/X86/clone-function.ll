; RUN: opt -S -passes="ipsccp<func-spec>" -funcspec-for-literal-constant=true \
; RUN:     -force-specialization < %s -o %t
; RUN: FileCheck %s < %t
; RUN: FileCheck %s < %t --check-prefix=BASEF
; RUN: opt -passes=verify %t -disable-output -auto-upgrade-debug-info=false

; Check that when a function ("foo") is cloned, local types are cloned along
; with their content.
; "isccp<func-spec>" is run for the sole purpose of triggering "foo" function
; cloning.

; Derived from the following C++ snippet.
; Compiled with `clang test.cpp -emit-llvm -o test.ll -S -g -O2`, then reduced.
;
; void external();
; __attribute__((always_inline)) void f() {
;   struct Keep {
;     int w;
;
;     void keep_f() {}
;   } keep_var;
;   Keep *ptr_to_keep = nullptr;
;   external();
; }
; void foo(int x) {
;   f();
;   struct Base {
;     virtual void base_f() = 0;
;     virtual ~Base() = default;
;   };
;   struct LocalType : Base {
;     struct NestedType {
;       struct InnerType {
;         int z;
;
;         void inner_f() {}
;       } si;
;
;       void nested_f() {}
;     } sn;
;
;     void local_f() {}
;     void base_f() override {}
;   } sl;
;   LocalType::NestedType *ptr_to_cloned;
; }
; void bar() { foo(0); }

; Original function:
; CHECK: define {{.*}} void @_Z3fooi({{.*}} !dbg ![[FOO_SP_ORIG:[0-9]+]]
; CHECK:    #dbg_declare(ptr poison, ![[KEEP_VAR:[0-9]+]],
; CHECK:    #dbg_declare(ptr {{.*}}, ![[PTR_TO_KEEP:[0-9]+]],

; Cloned function:
; CHECK: define {{.*}} void @_Z3fooi.specialized.1({{.*}} !dbg ![[FOO_SP_COPY:[0-9]+]]
; CHECK:    #dbg_declare(ptr poison, ![[KEEP_VAR]],
; CHECK:    #dbg_declare(ptr {{.*}}, ![[PTR_TO_KEEP]],

; Inlined subprogram type should not be cloned, as well as type elements.
; CHECK-DAG: ![[F_SP:[0-9]+]] = distinct !DISubprogram(name: "f", {{.*}}, retainedNodes: ![[F_SP_RN:[0-9]+]])
; CHECK-DAG: ![[F_SP_RN]] = !{![[KEEP:[0-9]+]], ![[KEEP_VAR]], ![[PTR_TO_KEEP]]}
; CHECK-DAG: ![[KEEP]] = distinct !DICompositeType({{.*}}, name: "Keep", scope: ![[F_SP]], {{.*}}, elements: ![[KEEP_ELTS:[0-9]+]])
; CHECK-DAG: ![[KEEP_ELTS]] = !{![[KEEP_W:[0-9]+]], ![[KEEP_F:[0-9]+]]}
; CHECK-DAG: ![[KEEP_W]] = !DIDerivedType(tag: DW_TAG_member, name: "w", scope: ![[KEEP]],
; CHECK-DAG: ![[KEEP_F]] = !DISubprogram(name: "keep_f", scope: ![[KEEP]],

; Inlined subprogram variable should not be cloned.
; CHECK-DAG: ![[KEEP_VAR]] = !DILocalVariable(name: "keep_var", scope: ![[F_SP]], {{.*}}, type: ![[KEEP]])

; Scopeless type derived from a local non-cloned type should not be cloned either.
; CHECK-DAG: ![[PTR_TO_KEEP]] = !DILocalVariable(name: "ptr_to_keep", scope: ![[F_SP]], {{.*}}, type: ![[KEPT_DERIVED_TYPE:[0-9]+]])
; CHECK-DAG: ![[KEPT_DERIVED_TYPE]] = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: ![[KEEP]],

; Original function DISubprogram:
; CHECK-DAG: ![[FOO_SP_ORIG]] = distinct !DISubprogram(name: "foo", {{.*}}, retainedNodes: ![[FOO_SP_RN_ORIG:[0-9]+]])
; CHECK-DAG: ![[FOO_SP_RN_ORIG]] = !{![[LOCAL_TYPE_ORIG:[0-9]+]], {{.*}}, ![[SL_ORIG:[0-9]+]], ![[PTR_TO_CLONED_ORIG:[0-9]+]]}

; Cloned function DISubprogram:
; CHECK-DAG: ![[FOO_SP_COPY]] = distinct !DISubprogram(name: "foo", {{.*}}, retainedNodes: ![[FOO_SP_RN_COPY:[0-9]+]])
; CHECK-DAG: ![[FOO_SP_RN_COPY]] = !{![[LOCAL_TYPE_COPY:[0-9]+]], {{.*}}, ![[SL_COPY:[0-9]+]], ![[PTR_TO_CLONED_COPY:[0-9]+]]}

; Local type declaration should be cloned along with its member function and
; variable elements, transitively:
; CHECK-DAG: ![[SL_ORIG]] = !DILocalVariable(name: "sl", scope: ![[FOO_SP_ORIG]], {{.*}}, type: ![[LOCAL_TYPE_ORIG]])
; CHECK-DAG: ![[SL_COPY]] = !DILocalVariable(name: "sl", scope: ![[FOO_SP_COPY]], {{.*}}, type: ![[LOCAL_TYPE_COPY]])
; CHECK-DAG: ![[LOCAL_TYPE_ORIG]] = distinct !DICompositeType({{.*}}, name: "LocalType", scope: ![[FOO_SP_ORIG]], {{.*}}, elements: ![[LOCAL_TYPE_ELTS_ORIG:[0-9]+]])
; CHECK-DAG: ![[LOCAL_TYPE_COPY]] = distinct !DICompositeType({{.*}}, name: "LocalType", scope: ![[FOO_SP_COPY]], {{.*}}, elements: ![[LOCAL_TYPE_ELTS_COPY:[0-9]+]])
; CHECK-DAG: ![[LOCAL_TYPE_ELTS_ORIG]] = !{![[LOCAL_TYPE_INH_ORIG:[0-9]+]], ![[SN_ORIG:[0-9]+]], ![[LOCAL_F_ORIG:[0-9]+]], ![[BASE_F_ORIG:[0-9]+]]}
; CHECK-DAG: ![[LOCAL_TYPE_ELTS_COPY]] = !{![[LOCAL_TYPE_INH_COPY:[0-9]+]], ![[SN_COPY:[0-9]+]], ![[LOCAL_F_COPY:[0-9]+]], ![[BASE_F_COPY:[0-9]+]]}
; CHECK-DAG: ![[LOCAL_F_ORIG]] = !DISubprogram(name: "local_f", scope: ![[LOCAL_TYPE_ORIG]],
; CHECK-DAG: ![[LOCAL_F_COPY]] = !DISubprogram(name: "local_f", scope: ![[LOCAL_TYPE_COPY]],
; CHECK-DAG: ![[LOCAL_TYPE_INH_ORIG]] = !DIDerivedType(tag: DW_TAG_inheritance, scope: ![[LOCAL_TYPE_ORIG]],
; CHECK-DAG: ![[LOCAL_TYPE_INH_COPY]] = !DIDerivedType(tag: DW_TAG_inheritance, scope: ![[LOCAL_TYPE_COPY]],
; CHECK-DAG: ![[SN_ORIG]] = !DIDerivedType(tag: DW_TAG_member, name: "sn", scope: ![[LOCAL_TYPE_ORIG]], {{.*}}, baseType: ![[NESTED_TYPE_ORIG:[0-9]+]],
; CHECK-DAG: ![[SN_COPY]] = !DIDerivedType(tag: DW_TAG_member, name: "sn", scope: ![[LOCAL_TYPE_COPY]], {{.*}}, baseType: ![[NESTED_TYPE_COPY:[0-9]+]],

; CHECK-DAG: ![[NESTED_TYPE_ORIG]] = distinct !DICompositeType({{.*}}, name: "NestedType", scope: ![[LOCAL_TYPE_ORIG]], {{.*}}, elements: ![[NESTED_TYPE_ELTS_ORIG:[0-9]+]])
; CHECK-DAG: ![[NESTED_TYPE_COPY]] = distinct !DICompositeType({{.*}}, name: "NestedType", scope: ![[LOCAL_TYPE_COPY]], {{.*}}, elements: ![[NESTED_TYPE_ELTS_COPY:[0-9]+]])
; CHECK-DAG: ![[NESTED_TYPE_ELTS_ORIG]] = !{![[SI_ORIG:[0-9]+]], ![[NESTED_F_ORIG:[0-9]+]]}
; CHECK-DAG: ![[NESTED_TYPE_ELTS_COPY]] = !{![[SI_COPY:[0-9]+]], ![[NESTED_F_COPY:[0-9]+]]}
; CHECK-DAG: ![[NESTED_F_ORIG]] = !DISubprogram(name: "nested_f", scope: ![[NESTED_TYPE_ORIG]],
; CHECK-DAG: ![[NESTED_F_COPY]] = !DISubprogram(name: "nested_f", scope: ![[NESTED_TYPE_COPY]],
; CHECK-DAG: ![[SI_ORIG]] = !DIDerivedType(tag: DW_TAG_member, name: "si", scope: ![[NESTED_TYPE_ORIG]], {{.*}}, baseType: ![[INNER_TYPE_ORIG:[0-9]+]],
; CHECK-DAG: ![[SI_COPY]] = !DIDerivedType(tag: DW_TAG_member, name: "si", scope: ![[NESTED_TYPE_COPY]], {{.*}}, baseType: ![[INNER_TYPE_COPY:[0-9]+]],

; CHECK-DAG: ![[INNER_TYPE_ORIG]] = distinct !DICompositeType({{.*}}, name: "InnerType", scope: ![[NESTED_TYPE_ORIG]], {{.*}}, elements: ![[INNER_TYPE_ELTS_ORIG:[0-9]+]])
; CHECK-DAG: ![[INNER_TYPE_COPY]] = distinct !DICompositeType({{.*}}, name: "InnerType", scope: ![[NESTED_TYPE_COPY]], {{.*}}, elements: ![[INNER_TYPE_ELTS_COPY:[0-9]+]])
; CHECK-DAG: ![[INNER_TYPE_ELTS_ORIG]] = !{![[Z_ORIG:[0-9]+]], ![[INNER_F_ORIG:[0-9]+]]}
; CHECK-DAG: ![[INNER_TYPE_ELTS_COPY]] = !{![[Z_COPY:[0-9]+]], ![[INNER_F_COPY:[0-9]+]]}
; CHECK-DAG: ![[INNER_F_ORIG]] = !DISubprogram(name: "inner_f", scope: ![[INNER_TYPE_ORIG]],
; CHECK-DAG: ![[INNER_F_COPY]] = !DISubprogram(name: "inner_f", scope: ![[INNER_TYPE_COPY]],
; CHECK-DAG: ![[Z_ORIG]] = !DIDerivedType(tag: DW_TAG_member, name: "z", scope: ![[INNER_TYPE_ORIG]],
; CHECK-DAG: ![[Z_COPY]] = !DIDerivedType(tag: DW_TAG_member, name: "z", scope: ![[INNER_TYPE_COPY]],

; LocalType::base_f() declaration should be cloned, while only single
; definition exists (BASEF checks for that).
; CHECK-DAG: ![[BASE_F_ORIG]] = !DISubprogram(name: "base_f", scope: ![[LOCAL_TYPE_ORIG]]
; CHECK-DAG: ![[BASE_F_COPY]] = !DISubprogram(name: "base_f", scope: ![[LOCAL_TYPE_COPY]]
; CHECK-DAG: ![[BASE_F_DEF:[0-9]+]] = distinct !DISubprogram(name: "base_f", {{.*}}, scope: ![[LOCAL_TYPE_ORIG]],{{.*}}DISPFlagDefinition
; BASEF:     base_f{{.*}}DISPFlagDefinition
; BASEF-NOT: base_f{{.*}}DISPFlagDefinition

; Derived type whose base type is cloned (pointer to LocalType::NestedType)
; should be cloned too (even though it is scopeless).
; CHECK-DAG: ![[PTR_TO_CLONED_ORIG]] = !DILocalVariable(name: "ptr_to_cloned", scope: ![[FOO_SP_ORIG]], {{.*}}, type: ![[PTR_TYPE_ORIG:[0-9]+]])
; CHECK-DAG: ![[PTR_TO_CLONED_COPY]] = !DILocalVariable(name: "ptr_to_cloned", scope: ![[FOO_SP_COPY]], {{.*}}, type: ![[PTR_TYPE_COPY:[0-9]+]])
; CHECK-DAG: ![[PTR_TYPE_ORIG]] = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: ![[NESTED_TYPE_ORIG]],
; CHECK-DAG: ![[PTR_TYPE_COPY]] = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: ![[NESTED_TYPE_COPY]],

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define dso_local void @_Z3fooi(i32 noundef %x) #0 !dbg !7 {
entry:
  %x.addr = alloca i32, align 4
  store i32 %x, ptr %x.addr, align 4
    #dbg_declare(ptr poison, !51, !DIExpression(), !65)
    #dbg_declare(ptr poison, !63, !DIExpression(), !67)
  ret void
}

define dso_local void @_Z3barv() #0 !dbg !68 {
entry:
  call void @_Z3fooi(i32 noundef 0), !dbg !69
  ret void
}

define internal void @_ZZ3fooiEN9LocalType6base_fEv(ptr noundef nonnull align 8 dereferenceable(12) %this) unnamed_addr #1 align 2 !dbg !70 {
entry:
  ret void
}

attributes #0 = { mustprogress noinline optnone uwtable }
attributes #1 = { likely_module_local mustprogress noinline nounwind optnone uwtable }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3, !4, !5}
!llvm.ident = !{!6}

!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus_14, file: !1, producer: "clang version 24.0.0git", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug, globals: !2)
!1 = !DIFile(filename: "test.cpp", directory: "/")
!2 = !{}
!3 = !{i32 7, !"Dwarf Version", i32 5}
!4 = !{i32 2, !"Debug Info Version", i32 3}
!5 = !{i32 2, !"debugger-tuning", !"gdb"}
!6 = !{!"clang version 24.0.0git"}
!7 = distinct !DISubprogram(name: "foo", linkageName: "_Z3fooi", scope: !1, file: !1, line: 11, type: !9, scopeLine: 11, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition, unit: !0, retainedNodes: !12)
!9 = !DISubroutineType(types: !10)
!10 = !{null, !11}
!11 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!12 = !{!13, !16, !48, !49}
!13 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "LocalType", scope: !7, file: !1, line: 17, size: 128, flags: DIFlagTypePassByReference | DIFlagNonTrivial, elements: !14)
!14 = !{!15, !28, !43, !47}
!15 = !DIDerivedType(tag: DW_TAG_inheritance, scope: !13, baseType: !16, extraData: i32 0)
!16 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "Base", scope: !7, file: !1, line: 13, size: 64, flags: DIFlagTypePassByReference | DIFlagNonTrivial, elements: !17)
!17 = !{}
!23 = !DISubprogram(name: "base_f", scope: !16, file: !1, line: 14, type: !24, scopeLine: 14, containingType: !16, virtualIndex: 0, flags: DIFlagPrototyped, spFlags: DISPFlagPureVirtual | DISPFlagLocalToUnit)
!24 = !DISubroutineType(types: !25)
!25 = !{null, !26}
!26 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !16, size: 64, flags: DIFlagArtificial | DIFlagObjectPointer)
!28 = !DIDerivedType(tag: DW_TAG_member, name: "sn", scope: !13, file: !1, line: 26, baseType: !29, size: 32, offset: 64)
!29 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "NestedType", scope: !13, file: !1, line: 18, size: 32, flags: DIFlagTypePassByValue, elements: !30)
!30 = !{!31, !39}
!31 = !DIDerivedType(tag: DW_TAG_member, name: "si", scope: !29, file: !1, line: 23, baseType: !32, size: 32)
!32 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "InnerType", scope: !29, file: !1, line: 19, size: 32, flags: DIFlagTypePassByValue, elements: !33)
!33 = !{!34, !35}
!34 = !DIDerivedType(tag: DW_TAG_member, name: "z", scope: !32, file: !1, line: 20, baseType: !11, size: 32)
!35 = !DISubprogram(name: "inner_f", scope: !32, file: !1, line: 22, type: !36, scopeLine: 22, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit)
!36 = !DISubroutineType(types: !37)
!37 = !{null, !38}
!38 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !32, size: 64, flags: DIFlagArtificial | DIFlagObjectPointer)
!39 = !DISubprogram(name: "nested_f", scope: !29, file: !1, line: 25, type: !40, scopeLine: 25, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit)
!40 = !DISubroutineType(types: !41)
!41 = !{null, !42}
!42 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !29, size: 64, flags: DIFlagArtificial | DIFlagObjectPointer)
!43 = !DISubprogram(name: "local_f", scope: !13, file: !1, line: 28, type: !44, scopeLine: 28, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit)
!44 = !DISubroutineType(types: !45)
!45 = !{null, !46}
!46 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !13, size: 64, flags: DIFlagArtificial | DIFlagObjectPointer)
!47 = !DISubprogram(name: "base_f", scope: !13, file: !1, line: 29, type: !44, scopeLine: 29, containingType: !13, virtualIndex: 0, flags: DIFlagPrototyped, spFlags: DISPFlagVirtual | DISPFlagLocalToUnit)
!48 = !DILocalVariable(name: "sl", scope: !7, file: !1, line: 30, type: !13)
!49 = !DILocalVariable(name: "ptr_to_cloned", scope: !7, file: !1, line: 31, type: !50)
!50 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !29, size: 64)
!51 = !DILocalVariable(name: "keep_var", scope: !52, file: !1, line: 7, type: !56)
!52 = distinct !DISubprogram(name: "f", linkageName: "_Z1fv", scope: !1, file: !1, line: 2, type: !53, scopeLine: 2, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition, unit: !0, retainedNodes: !55)
!53 = !DISubroutineType(types: !54)
!54 = !{null}
!55 = !{!56, !51, !63}
!56 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "Keep", scope: !52, file: !1, line: 3, size: 32, flags: DIFlagTypePassByValue, elements: !57)
!57 = !{!58, !59}
!58 = !DIDerivedType(tag: DW_TAG_member, name: "w", scope: !56, file: !1, line: 4, baseType: !11, size: 32)
!59 = !DISubprogram(name: "keep_f", scope: !56, file: !1, line: 6, type: !60, scopeLine: 6, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit)
!60 = !DISubroutineType(types: !61)
!61 = !{null, !62}
!62 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !56, size: 64, flags: DIFlagArtificial | DIFlagObjectPointer)
!63 = !DILocalVariable(name: "ptr_to_keep", scope: !52, file: !1, line: 8, type: !64)
!64 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !56, size: 64)
!65 = distinct !DILocation(line: 7, column: 5, scope: !52, inlinedAt: !66)
!66 = distinct !DILocation(line: 12, column: 3, scope: !7)
!67 = distinct !DILocation(line: 8, column: 9, scope: !52, inlinedAt: !66)
!68 = distinct !DISubprogram(name: "bar", linkageName: "_Z3barv", scope: !1, file: !1, line: 33, type: !53, scopeLine: 33, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition, unit: !0)
!69 = !DILocation(line: 33, column: 14, scope: !68)
!70 = distinct !DISubprogram(name: "base_f", linkageName: "_ZZ3fooiEN9LocalType6base_fEv", scope: !13, file: !1, line: 29, type: !44, scopeLine: 29, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition, unit: !0, declaration: !47, retainedNodes: !2)
