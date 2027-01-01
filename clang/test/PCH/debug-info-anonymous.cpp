// RUN: rm -rf %t
// RUN: split-file %s %t
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fmodules-debuginfo \
// RUN:   -building-pch-with-obj -x c++-header -emit-pch %t/a.h -o %t/a.pch
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -debug-info-kind=constructor \
// RUN:   -gcodeview -include-pch %t/a.pch -emit-llvm %t/a.cpp -o - | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-linux-gnu -fmodules-debuginfo -fmodules \
// RUN:   -x c++ -emit-module -fmodule-name=A %t/module.modulemap -o %t/a.pcm
// RUN: %clang_cc1 -triple x86_64-linux-gnu -debug-info-kind=constructor \
// RUN:   -fmodules -fmodule-file=%t/a.pcm -emit-llvm %t/a.cpp -o - | FileCheck %s

// When the constructor completes A, its anonymous members need definitions
// here, but named types stay in the PCH or module, even inside the union.
// CHECK-DAG: ![[A:[0-9]+]] = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "A",{{.*}}elements:
// CHECK-DAG: ![[S:[0-9]+]] = distinct !DICompositeType(tag: DW_TAG_structure_type, scope: ![[A]],{{.*}}elements:
// CHECK-DAG: ![[U:[0-9]+]] = distinct !DICompositeType(tag: DW_TAG_union_type, scope: ![[S]],{{.*}}elements:
// CHECK-DAG: !DIDerivedType(tag: DW_TAG_member, name: "x", scope: ![[U]],
// CHECK-DAG: !DIDerivedType(tag: DW_TAG_member, name: "y", scope: ![[U]],
// CHECK-DAG: !DIDerivedType(tag: DW_TAG_member, name: "m", scope: ![[U]],{{.*}}baseType: ![[M:[0-9]+]],
// CHECK-DAG: ![[M]] = !DICompositeType(tag: DW_TAG_structure_type, name: "Member",{{.*}}DIFlagFwdDecl
// CHECK-DAG: !DICompositeType(tag: DW_TAG_structure_type, name: "Named", scope: ![[A]],{{.*}}DIFlagFwdDecl

//--- module.modulemap
module A { header "a.h" }

//--- a.h
#pragma once
struct Member {
  Member(int);
  int value;
};

struct A {
  A(int);
  struct {
    union {
      int x;
      float y;
      Member m;
    };
  };
  struct Named {
    int z;
  } n;
};

//--- a.cpp
#include "a.h"
A::A(int i) : x(i) {}
