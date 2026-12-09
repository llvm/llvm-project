// RUN: %clang_cc1 %s -triple=i686-pc-windows-msvc -debug-info-kind=limited -gcodeview -gcodeview-alias-records -emit-llvm -o - | FileCheck %s

using Foo = char;
void foo(Foo f) {}

// CHECK: !{{[0-9]+}} = !{i32 2, !"CodeView", i32 1}
// CHECK: !{{[0-9]+}} = !{i32 7, !"CodeViewAliasRecords", i32 1}

// CHECK-DAG: ![[FOO:[0-9]+]] = !DIDerivedType(tag: DW_TAG_typedef, name: "Foo"
// CHECK-SAME: baseType: ![[CHAR:[0-9]+]]
// CHECK-DAG: ![[CHAR]] = !DIBasicType(name: "char"
// CHECK-DAG: !DILocalVariable(name: "f"
// CHECK-SAME type: ![[FOO]]
