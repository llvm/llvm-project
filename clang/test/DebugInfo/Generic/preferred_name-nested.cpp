// RUN: %clang_cc1 -triple x86_64-unk-unk -emit-llvm -debug-info-kind=limited -debugger-tuning=lldb -o - %s | FileCheck %s --check-prefixes=CHECK,LLDB
// RUN: %clang_cc1 -triple x86_64-unk-unk -emit-llvm -debug-info-kind=limited -debugger-tuning=gdb -o - %s | FileCheck %s --check-prefixes=CHECK,GDB
// RUN: %clang_cc1 -triple x86_64-windows -emit-llvm -debug-info-kind=limited -gcodeview -debugger-tuning=lldb -o - %s | FileCheck %s --check-prefixes=CHECK,LLDB

// Check that a record with a preferred name can be created while creating its
// own context.

struct Outer {
  template <class> struct Inner;
  using Preferred = Inner<int>;
  template <class> struct [[clang::preferred_name(Preferred)]] Inner {
    int m;
  };
  Preferred *p;
};
Outer::Inner<int> var;

// CHECK:      !DIGlobalVariable(name: "var",
// LLDB-SAME:    type: ![[PREFERRED:[0-9]+]],
// GDB-SAME:     type: ![[INNER:[0-9]+]],

// LLDB-DAG:   ![[PREFERRED]] = !DIDerivedType(tag: DW_TAG_typedef, name: "Preferred", scope: ![[OUTER:[0-9]+]], {{.*}}baseType: ![[INNER:[0-9]+]])
// CHECK-DAG:  ![[INNER]] = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "Inner<int>", scope: ![[OUTER:[0-9]+]], {{.*}}elements: ![[ELEMENTS:[0-9]+]],
// CHECK-DAG:  ![[OUTER]] = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "Outer",
// CHECK-DAG:  ![[ELEMENTS]] = !{![[M:[0-9]+]]}
// CHECK-DAG:  ![[M]] = !DIDerivedType(tag: DW_TAG_member, name: "m", scope: ![[INNER]],
