; RUN: opt -S -passes="ipsccp<func-spec>" -funcspec-for-literal-constant=true \
; RUN:     -force-specialization < %s -o %t
; RUN: FileCheck %s < %t
; RUN: FileCheck %s < %t --check-prefix=ARRAY
; RUN: opt -passes=verify %t -disable-output -auto-upgrade-debug-info=false

; Check that when a function ("foo") is cloned, local array types are cloned.
; "isccp<func-spec>" is run for the sole purpose of triggering "foo" function
; cloning.

; Derived from the following C++ snippet.
; Compiled with `clang clone-array.cpp -emit-llvm -o clone-array.ll -S -g -O0`,
; then reduced.
;
; void external();
; __attribute__((always_inline)) void f() {
;   struct KeepType {
;   };
;   using ArrayKeepType = KeepType[10];
;   ArrayKeepType keep_arr_var;
;   external();
; }
; void foo(int x) {
;   f();
;   struct LocalType {
;   };
;   using LocalArrayType = LocalType[11];
;   LocalArrayType local_arr_var;
; }
; void bar() { foo(0); }

; Original function:
; CHECK: define {{.*}} void @_Z3fooi({{.*}} !dbg ![[FOO_SP_ORIG:[0-9]+]]
; CHECK:    #dbg_declare(ptr poison, ![[KEEP_ARR_VAR:[0-9]+]],
; CHECK:    #dbg_declare(ptr poison, ![[LOCAL_ARR_VAR_ORIG:[0-9]+]],

; Cloned function:
; CHECK: define {{.*}} void @_Z3fooi.specialized.1({{.*}} !dbg ![[FOO_SP_COPY:[0-9]+]]
; CHECK:    #dbg_declare(ptr poison, ![[KEEP_ARR_VAR]],
; CHECK:    #dbg_declare(ptr poison, ![[LOCAL_ARR_VAR_COPY:[0-9]+]],

; As inlined subprogram is not cloned, its local array type should not be
; cloned as well.
; CHECK-DAG: ![[F_SP:[0-9]+]] = distinct !DISubprogram(name: "f", {{.*}}, retainedNodes: ![[F_SP_RN:[0-9]+]])
; CHECK-DAG: ![[F_SP_RN]] = !{![[KEEP_TYPE:[0-9]+]], ![[ARRAY_KEEP_TYPEDEF:[0-9]+]]}
; CHECK-DAG: ![[KEEP_TYPE]] = distinct !DICompositeType({{.*}}, name: "KeepType", scope: ![[F_SP]],
; CHECK-DAG: ![[ARRAY_KEEP_TYPEDEF]] = !DIDerivedType({{.*}}, name: "ArrayKeepType", {{.*}}, baseType: ![[ARRAY_KEEP_TYPE:[0-9]+]])
; CHECK-DAG: ![[ARRAY_KEEP_TYPE]] = !DICompositeType(tag: DW_TAG_array_type, baseType: ![[KEEP_TYPE]],

; Inlined subprogram variable should not be cloned.
; CHECK-DAG: ![[KEEP_ARR_VAR]] = !DILocalVariable(name: "keep_arr_var", scope: ![[F_SP]], {{.*}}, type: ![[ARRAY_KEEP_TYPEDEF]])

; Original function DISubprogram:
; CHECK-DAG: ![[FOO_SP_ORIG]] = distinct !DISubprogram(name: "foo", {{.*}}, retainedNodes: ![[FOO_SP_RN_ORIG:[0-9]+]])
; CHECK-DAG: ![[FOO_SP_RN_ORIG]] = !{![[LOCAL_TYPE_ORIG:[0-9]+]], ![[LOCAL_TYPEDEF_ORIG:[0-9]+]]}

; Cloned function DISubprogram:
; CHECK-DAG: ![[FOO_SP_COPY]] = distinct !DISubprogram(name: "foo", {{.*}}, retainedNodes: ![[FOO_SP_RN_COPY:[0-9]+]])
; CHECK-DAG: ![[FOO_SP_RN_COPY]] = !{![[LOCAL_TYPE_COPY:[0-9]+]], ![[LOCAL_TYPEDEF_COPY:[0-9]+]]}

; Local array type should be cloned:
; CHECK-DAG: ![[LOCAL_ARR_VAR_ORIG]] = !DILocalVariable(name: "local_arr_var", scope: ![[FOO_SP_ORIG]], {{.*}}, type: ![[LOCAL_TYPEDEF_ORIG]])
; CHECK-DAG: ![[LOCAL_ARR_VAR_COPY]] = !DILocalVariable(name: "local_arr_var", scope: ![[FOO_SP_COPY]], {{.*}}, type: ![[LOCAL_TYPEDEF_COPY]])
; CHECK-DAG: ![[LOCAL_TYPEDEF_ORIG]] = !DIDerivedType({{.*}}, name: "LocalArrayType", scope: ![[FOO_SP_ORIG]], {{.*}}, baseType: ![[LOCAL_ARR_TYPE_ORIG:[0-9]+]])
; CHECK-DAG: ![[LOCAL_TYPEDEF_COPY]] = !DIDerivedType({{.*}}, name: "LocalArrayType", scope: ![[FOO_SP_COPY]], {{.*}}, baseType: ![[LOCAL_ARR_TYPE_COPY:[0-9]+]])
; CHECK-DAG: ![[LOCAL_ARR_TYPE_ORIG]] = !DICompositeType(tag: DW_TAG_array_type, baseType: ![[LOCAL_TYPE_ORIG]],
; CHECK-DAG: ![[LOCAL_ARR_TYPE_COPY]] = !DICompositeType(tag: DW_TAG_array_type, baseType: ![[LOCAL_TYPE_COPY]],

; Check that the total number of array types is expected:
; ARRAY-COUNT-3: DW_TAG_array_type
; ARRAY-NOT:     DW_TAG_array_type

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; Function Attrs: mustprogress noinline optnone uwtable
define dso_local void @_Z3fooi(i32 noundef %x) #0 !dbg !6 {
entry:
  %x.addr = alloca i32, align 4
  store i32 %x, ptr %x.addr, align 4
    #dbg_declare(ptr poison, !17, !DIExpression(), !27)
    #dbg_declare(ptr poison, !29, !DIExpression(), !30)
  ret void
}

; Function Attrs: mustprogress noinline optnone uwtable
define dso_local void @_Z3barv() #0 !dbg !31 {
entry:
  call void @_Z3fooi(i32 noundef 0), !dbg !32
  ret void
}

attributes #0 = { mustprogress noinline optnone uwtable }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3, !4}
!llvm.ident = !{!5}

!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus_14, file: !1, producer: "clang version 24.0.0git", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "clone-array.cpp", directory: "/")
!2 = !{i32 7, !"Dwarf Version", i32 5}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !{i32 2, !"debugger-tuning", !"gdb"}
!5 = !{!"clang version 24.0.0git"}
!6 = distinct !DISubprogram(name: "foo", linkageName: "_Z3fooi", scope: !1, file: !1, line: 12, type: !7, scopeLine: 12, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition, unit: !0, retainedNodes: !10)
!7 = !DISubroutineType(types: !8)
!8 = !{null, !9}
!9 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!10 = !{!11, !13}
!11 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "LocalType", scope: !6, file: !1, line: 14, size: 32, flags: DIFlagTypePassByValue, elements: !12)
!12 = !{}
!13 = !DIDerivedType(tag: DW_TAG_typedef, name: "LocalArrayType", scope: !6, file: !1, line: 17, baseType: !14)
!14 = !DICompositeType(tag: DW_TAG_array_type, baseType: !11, size: 352, elements: !15)
!15 = !{!16}
!16 = !DISubrange(count: 11)
!17 = !DILocalVariable(name: "keep_arr_var", scope: !18, file: !1, line: 9, type: !23)
!18 = distinct !DISubprogram(name: "f", linkageName: "_Z1fv", scope: !1, file: !1, line: 2, type: !19, scopeLine: 2, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition, unit: !0, retainedNodes: !21)
!19 = !DISubroutineType(types: !20)
!20 = !{null}
!21 = !{!22, !23}
!22 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "KeepType", scope: !18, file: !1, line: 3, size: 32, flags: DIFlagTypePassByValue, elements: !12)
!23 = !DIDerivedType(tag: DW_TAG_typedef, name: "ArrayKeepType", scope: !18, file: !1, line: 8, baseType: !24)
!24 = !DICompositeType(tag: DW_TAG_array_type, baseType: !22, size: 320, elements: !25)
!25 = !{!26}
!26 = !DISubrange(count: 10)
!27 = distinct !DILocation(line: 9, column: 14, scope: !18, inlinedAt: !28)
!28 = distinct !DILocation(line: 13, column: 3, scope: !6)
!29 = !DILocalVariable(name: "local_arr_var", scope: !6, file: !1, line: 18, type: !13)
!30 = !DILocation(line: 18, column: 18, scope: !6)
!31 = distinct !DISubprogram(name: "bar", linkageName: "_Z3barv", scope: !1, file: !1, line: 20, type: !19, scopeLine: 20, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition, unit: !0)
!32 = !DILocation(line: 20, column: 14, scope: !31)
